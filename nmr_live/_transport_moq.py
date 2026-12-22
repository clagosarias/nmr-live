"""WebTransport / Media over QUIC (MoQ) progressive live transport for NMR2.5.

Maps NMR2.5 Progressive KLT Eigenchannel Tiers (`NMR2_FLAG_PROGRESSIVE_KLT = 0x20`,
`V3_PROG_TAG = 0x04`) onto independent QUIC priority tracks with zero wire byte
duplication and zero server re-encoding:

  - Track 0 (`MOQ_TRACK_CONTROL`):      Reliable control (`INIT`, `BLOCK_META`, `DONE`, `ERROR`, `STEER_ACK`).
  - Track 1 (`MOQ_TRACK_TIER0_BASE`):   Reliable high-priority Base KLT (`ch 0..5` + MVs + prog header).
  - Track 2 (`MOQ_TRACK_TIER1_MID`):    Droppable medium-priority Mid KLT (`ch 6..10` raw tier payload).
  - Track 3 (`MOQ_TRACK_TIER2_DETAIL`): Droppable low-priority Detail KLT (`ch 11..15` raw tier payload).

Client -> Server prompt and structured camera/action steering events travel over
unreliable QUIC datagrams (`MOQ_DGRAM_*`) with monotonic sequence numbers for
latest-wins deduplication and 1-RTT latency telemetry.

The wire framing, progressive track splitter, deadline-aware reassembler, and
WAN network simulator are pure stdlib + `nmr_live._codec_wire` (zero extra deps).
Real QUIC/HTTP3 WebTransport serving (`MoqWebTransportServer`) activates when
optional `aioquic` is installed; otherwise clients fall back seamlessly to HTTP
chunked `/api/live/stream/nmrl`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nmr_live._codec_wire import (
    _NMR2_RANS_V3_PROG_TAG,
    _chunk_rans_offset,
    _parse_v3_progressive_header,
)

MOQ_VERSION = 0x10

# Server -> Client MoQ Track IDs (ordered by descending QUIC priority / ascending urgency)
MOQ_TRACK_CONTROL = 0x00
MOQ_TRACK_TIER0_BASE = 0x01
MOQ_TRACK_TIER1_MID = 0x02
MOQ_TRACK_TIER2_DETAIL = 0x03

# Control message subtypes on MOQ_TRACK_CONTROL
MOQ_CTRL_INIT = 1
MOQ_CTRL_BLOCK_META = 2
MOQ_CTRL_DONE = 3
MOQ_CTRL_ERROR = 4
MOQ_CTRL_STEER_ACK = 5

# Client -> Server unreliable QUIC datagram message types
MOQ_DGRAM_PROMPT_STEER = 0x10
MOQ_DGRAM_CAMERA_ACTION = 0x11
MOQ_DGRAM_TIER_CAP = 0x12
MOQ_DGRAM_PING = 0x13

# 16-byte big-endian object header:
# version(u8), track_id(u8), subtype_or_flags(u16), group_id(u32), object_id(u32), payload_len(u32)
_MOQ_OBJ_HDR = struct.Struct(">BBHIII")

# 16-byte big-endian datagram header:
# version(u8), msg_type(u8), reserved(u16), seq(u32), client_ts_us(u64)
_MOQ_DGRAM_HDR = struct.Struct(">BBHIQ")

# Valid QUIC stream priority urgencies (0 = highest, 3 = lowest)
MOQ_TRACK_URGENCY: dict[int, int] = {
    MOQ_TRACK_CONTROL: 0,
    MOQ_TRACK_TIER0_BASE: 1,
    MOQ_TRACK_TIER1_MID: 2,
    MOQ_TRACK_TIER2_DETAIL: 3,
}


def moq_quic_available() -> bool:
    """Return True if optional `aioquic` (WebTransport/HTTP3) is importable."""
    try:
        import aioquic  # noqa: F401
        from aioquic.h3.connection import H3Connection  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class MoqObject:
    """Single self-delimited NMR-MoQ track object (maps 1:1 to a QUIC unidirectional stream)."""

    track_id: int
    subtype: int
    group_id: int
    object_id: int
    payload: bytes

    @property
    def urgency(self) -> int:
        return MOQ_TRACK_URGENCY.get(self.track_id, 3)

    @property
    def droppable(self) -> bool:
        return self.track_id in (MOQ_TRACK_TIER1_MID, MOQ_TRACK_TIER2_DETAIL)


@dataclass(frozen=True)
class MoqSteeringDatagram:
    """Client -> Server unreliable QUIC datagram for prompt/camera steering or tier preference."""

    msg_type: int
    seq: int
    client_ts_us: int
    body: dict[str, Any]


@dataclass(frozen=True)
class ProgressiveChunkTracks:
    """Zero-copy partition of one NMR2.5 chunk into 3 progressive MoQ track payloads.

    Invariant: ``len(tier0_base) + len(tier1_mid) + len(tier2_detail) == len(original_chunk)``.
    For non-progressive or all-zero chunks, ``tier0_base == chunk`` and ``tier1_mid == tier2_detail == b""``.
    """

    tier0_base: bytes
    tier1_mid: bytes
    tier2_detail: bytes
    is_progressive: bool

    @property
    def total_bytes(self) -> int:
        return len(self.tier0_base) + len(self.tier1_mid) + len(self.tier2_detail)


def split_chunk_progressive_tracks(chunk: bytes, channels: int = 16) -> ProgressiveChunkTracks:
    """Partition an NMR2/NMR2.5 chunk into Base (`0x01`), Mid (`0x02`), and Detail (`0x03`) MoQ payloads.

    Zero bytes are duplicated or rewritten:
      - ``tier0_base`` is directly decodable by `nmr_decoder_decode_chunk_tier` (Tier 0).
      - ``tier0_base + tier1_mid`` is directly decodable as Tier 0+1.
      - ``tier0_base + tier1_mid + tier2_detail`` equals the exact original Full chunk.
    """
    if not chunk:
        raise ValueError("Empty NMR2 chunk cannot be split into MoQ tracks")
    rans_off = _chunk_rans_offset(chunk, channels)
    if rans_off is None or chunk[rans_off] != _NMR2_RANS_V3_PROG_TAG:
        return ProgressiveChunkTracks(
            tier0_base=chunk,
            tier1_mid=b"",
            tier2_detail=b"",
            is_progressive=False,
        )
    parsed = _parse_v3_progressive_header(memoryview(chunk)[rans_off:])
    if parsed is None:
        raise ValueError("Invalid progressive KLT rANS header in chunk")
    hdr_len, (l0, l1, l2), present = parsed
    off0 = rans_off + hdr_len + l0
    off1 = off0 + (l1 if present >= 1 else 0)
    off2 = off1 + (l2 if present >= 2 else 0)
    return ProgressiveChunkTracks(
        tier0_base=chunk[:off0],
        tier1_mid=chunk[off0:off1],
        tier2_detail=chunk[off1:off2],
        is_progressive=True,
    )


def pack_moq_object(
    *,
    track_id: int,
    group_id: int,
    object_id: int,
    payload: bytes,
    subtype: int = 0,
) -> bytes:
    """Serialize one `MoqObject` with a 16-byte big-endian header."""
    if track_id not in MOQ_TRACK_URGENCY:
        raise ValueError(f"Unsupported MoQ track_id: {track_id}")
    if subtype < 0 or subtype > 0xFFFF:
        raise ValueError(f"subtype out of uint16 range: {subtype}")
    if group_id < 0 or group_id > 0xFFFFFFFF or object_id < 0 or object_id > 0xFFFFFFFF:
        raise ValueError("group_id/object_id out of uint32 range")
    hdr = _MOQ_OBJ_HDR.pack(
        MOQ_VERSION,
        track_id,
        subtype,
        group_id,
        object_id,
        len(payload),
    )
    return hdr + payload


def unpack_moq_object(data: bytes | memoryview) -> MoqObject:
    """Parse and strictly validate a serialized `MoqObject`."""
    if len(data) < _MOQ_OBJ_HDR.size:
        raise ValueError("Truncated MoQ object header")
    version, track_id, subtype, group_id, object_id, payload_len = _MOQ_OBJ_HDR.unpack_from(data, 0)
    if version != MOQ_VERSION:
        raise ValueError(f"Unsupported MoQ version: 0x{version:02x}")
    if track_id not in MOQ_TRACK_URGENCY:
        raise ValueError(f"Unsupported MoQ track_id: {track_id}")
    expected_len = _MOQ_OBJ_HDR.size + payload_len
    if len(data) != expected_len:
        raise ValueError(f"MoQ object length mismatch: expected {expected_len}, got {len(data)}")
    return MoqObject(
        track_id=track_id,
        subtype=subtype,
        group_id=group_id,
        object_id=object_id,
        payload=bytes(data[_MOQ_OBJ_HDR.size :]),
    )


def pack_steer_datagram(
    msg_type: int,
    body: dict[str, Any],
    *,
    seq: int,
    client_ts_us: int | None = None,
) -> bytes:
    """Serialize a client -> server unreliable QUIC steering/control datagram."""
    if msg_type not in (
        MOQ_DGRAM_PROMPT_STEER,
        MOQ_DGRAM_CAMERA_ACTION,
        MOQ_DGRAM_TIER_CAP,
        MOQ_DGRAM_PING,
    ):
        raise ValueError(f"Unsupported MoQ datagram msg_type: 0x{msg_type:02x}")
    ts_us = int(time.monotonic() * 1_000_000) if client_ts_us is None else int(client_ts_us)
    raw_body = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hdr = _MOQ_DGRAM_HDR.pack(MOQ_VERSION, msg_type, 0, int(seq) & 0xFFFFFFFF, ts_us & 0xFFFFFFFFFFFFFFFF)
    return hdr + raw_body


def unpack_steer_datagram(data: bytes | memoryview) -> MoqSteeringDatagram:
    """Parse and validate a client -> server steering datagram."""
    if len(data) < _MOQ_DGRAM_HDR.size:
        raise ValueError("Truncated MoQ steering datagram")
    version, msg_type, reserved, seq, ts_us = _MOQ_DGRAM_HDR.unpack_from(data, 0)
    if version != MOQ_VERSION or reserved != 0:
        raise ValueError(f"Invalid MoQ datagram header: version=0x{version:02x}, reserved={reserved}")
    if msg_type not in (
        MOQ_DGRAM_PROMPT_STEER,
        MOQ_DGRAM_CAMERA_ACTION,
        MOQ_DGRAM_TIER_CAP,
        MOQ_DGRAM_PING,
    ):
        raise ValueError(f"Unsupported MoQ datagram msg_type: 0x{msg_type:02x}")
    raw_json = bytes(data[_MOQ_DGRAM_HDR.size :]).decode("utf-8")
    parsed = json.loads(raw_json) if raw_json else {}
    if not isinstance(parsed, dict):
        raise ValueError("MoQ steering datagram body must be a JSON object")
    return MoqSteeringDatagram(msg_type=msg_type, seq=seq, client_ts_us=ts_us, body=parsed)


def pack_chunk_moq_objects(
    chunk: bytes,
    *,
    group_id: int,
    object_id: int,
    channels: int = 16,
    max_tier: int = 2,
) -> list[bytes]:
    """Pack one NMR2/NMR2.5 chunk into 1..3 prioritized `MoqObject` byte payloads."""
    if max_tier not in (0, 1, 2):
        raise ValueError(f"max_tier must be 0, 1, or 2, got {max_tier}")
    tracks = split_chunk_progressive_tracks(chunk, channels=channels)
    objs = [
        pack_moq_object(
            track_id=MOQ_TRACK_TIER0_BASE,
            group_id=group_id,
            object_id=object_id,
            payload=tracks.tier0_base,
            subtype=1 if tracks.is_progressive else 0,
        )
    ]
    if tracks.is_progressive and max_tier >= 1 and tracks.tier1_mid:
        objs.append(
            pack_moq_object(
                track_id=MOQ_TRACK_TIER1_MID,
                group_id=group_id,
                object_id=object_id,
                payload=tracks.tier1_mid,
                subtype=1,
            )
        )
    if tracks.is_progressive and max_tier >= 2 and tracks.tier2_detail:
        objs.append(
            pack_moq_object(
                track_id=MOQ_TRACK_TIER2_DETAIL,
                group_id=group_id,
                object_id=object_id,
                payload=tracks.tier2_detail,
                subtype=1,
            )
        )
    return objs


@dataclass
class _PendingChunkSlot:
    group_id: int
    object_id: int
    tier0: bytes | None = None
    tier1: bytes | None = None
    tier2: bytes | None = None
    is_progressive: bool = False
    first_arrival_ms: float = 0.0
    base_arrival_ms: float | None = None


@dataclass(frozen=True)
class ReassembledChunk:
    """Contiguous progressive chunk ready for `NmrV2Decoder.decode_chunk` with zero header rewriting."""

    group_id: int
    object_id: int
    chunk_bytes: bytes
    delivered_tier: int  # 0 (Base), 1 (Base+Mid), or 2 (Full)
    base_arrival_ms: float
    emit_ms: float
    dropped_tiers: tuple[int, ...]


class MoqChunkReassembler:
    """Deadline-aware client reassembler for prioritized NMR2.5 progressive MoQ tracks.

    Guarantees contiguous prefix delivery (`T0`, `T0+T1`, or `T0+T1+T2`):
      - Emits immediately once all expected tiers up to `target_max_tier` arrive.
      - Emits the highest contiguous prefix (`T0` or `T0+T1`) once `tier_wait_ms`
        elapses after `tier0_base` arrival, preventing head-of-line stalls when
        droppable detail tiers are lost or delayed under congestion.
      - Discards orphaned `T2` payloads when `T1` is missing to maintain strict
        NMR2.5 prefix boundary conformance.
    """

    def __init__(self, *, tier_wait_ms: float = 25.0, target_max_tier: int = 2) -> None:
        if target_max_tier not in (0, 1, 2):
            raise ValueError(f"target_max_tier must be 0, 1, or 2, got {target_max_tier}")
        self.tier_wait_ms = max(0.0, float(tier_wait_ms))
        self.target_max_tier = int(target_max_tier)
        self._slots: dict[int, _PendingChunkSlot] = {}
        self._emitted: set[int] = set()
        self.tier_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self.late_or_orphaned_objects: int = 0

    def ingest(self, obj: MoqObject, *, now_ms: float) -> ReassembledChunk | None:
        """Ingest one media `MoqObject`; returns a `ReassembledChunk` if immediately complete."""
        if obj.track_id not in (MOQ_TRACK_TIER0_BASE, MOQ_TRACK_TIER1_MID, MOQ_TRACK_TIER2_DETAIL):
            return None
        oid = obj.object_id
        if oid in self._emitted:
            self.late_or_orphaned_objects += 1
            return None

        slot = self._slots.get(oid)
        if slot is None:
            slot = _PendingChunkSlot(
                group_id=obj.group_id,
                object_id=oid,
                first_arrival_ms=now_ms,
            )
            self._slots[oid] = slot

        if obj.track_id == MOQ_TRACK_TIER0_BASE:
            slot.tier0 = obj.payload
            slot.is_progressive = bool(obj.subtype & 1)
            slot.base_arrival_ms = now_ms
        elif obj.track_id == MOQ_TRACK_TIER1_MID:
            slot.tier1 = obj.payload
        elif obj.track_id == MOQ_TRACK_TIER2_DETAIL:
            slot.tier2 = obj.payload

        if self._slot_is_complete(slot):
            return self._finalize_slot(oid, now_ms=now_ms)
        return None

    def flush_ready(self, *, now_ms: float, force: bool = False) -> list[ReassembledChunk]:
        """Emit all buffered chunks whose `tier0_base` arrived and whose tier-wait deadline elapsed."""
        ready_oids: list[int] = []
        for oid in sorted(self._slots):
            slot = self._slots[oid]
            if slot.tier0 is None or slot.base_arrival_ms is None:
                continue
            if force or self._slot_is_complete(slot) or (now_ms - slot.base_arrival_ms) >= self.tier_wait_ms:
                ready_oids.append(oid)
        return [self._finalize_slot(oid, now_ms=now_ms) for oid in ready_oids]

    def _slot_is_complete(self, slot: _PendingChunkSlot) -> bool:
        if slot.tier0 is None:
            return False
        if not slot.is_progressive or self.target_max_tier == 0:
            return True
        if self.target_max_tier == 1:
            return slot.tier1 is not None
        return slot.tier1 is not None and slot.tier2 is not None

    def _finalize_slot(self, oid: int, *, now_ms: float) -> ReassembledChunk:
        slot = self._slots.pop(oid)
        assert slot.tier0 is not None and slot.base_arrival_ms is not None
        self._emitted.add(oid)

        if not slot.is_progressive:
            delivered_tier = 2
            chunk_bytes = slot.tier0
            dropped: tuple[int, ...] = ()
        elif self.target_max_tier >= 2 and slot.tier1 is not None and slot.tier2 is not None:
            delivered_tier = 2
            chunk_bytes = slot.tier0 + slot.tier1 + slot.tier2
            dropped = ()
        elif self.target_max_tier >= 1 and slot.tier1 is not None:
            delivered_tier = 1
            chunk_bytes = slot.tier0 + slot.tier1
            dropped = (2,) if self.target_max_tier >= 2 else ()
        else:
            delivered_tier = 0
            chunk_bytes = slot.tier0
            if slot.tier2 is not None:
                self.late_or_orphaned_objects += 1
            dropped = tuple(t for t in (1, 2) if t <= self.target_max_tier)

        self.tier_counts[delivered_tier] += 1
        return ReassembledChunk(
            group_id=slot.group_id,
            object_id=oid,
            chunk_bytes=chunk_bytes,
            delivered_tier=delivered_tier,
            base_arrival_ms=slot.base_arrival_ms,
            emit_ms=now_ms,
            dropped_tiers=dropped,
        )


@dataclass
class SteeringSeqTracker:
    """Latest-wins deduplication and telemetry for client -> server steering datagrams."""

    last_seq: int = -1
    received: int = 0
    dropped_out_of_order: int = 0
    latest_camera: dict[str, Any] = field(default_factory=dict)

    def accept(self, dgram: MoqSteeringDatagram) -> bool:
        """Return True if `dgram` is strictly newer than the last accepted sequence number."""
        if dgram.seq <= self.last_seq:
            self.dropped_out_of_order += 1
            return False
        self.last_seq = dgram.seq
        self.received += 1
        if dgram.msg_type == MOQ_DGRAM_CAMERA_ACTION:
            self.latest_camera = dict(dgram.body)
        return True


def _generate_dev_self_signed_cert() -> tuple[bytes, bytes, str]:
    """Generate an ephemeral 14-day ECDSA P-256 cert compatible with WebTransport `serverCertificateHashes`."""
    try:
        import datetime
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        raise RuntimeError(
            "Generating a WebTransport dev certificate requires the optional 'cryptography' package"
        ) from exc

    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=13))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(__import__("ipaddress").IPv4Address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    der = cert.public_bytes(serialization.Encoding.DER)
    cert_hash_b64 = base64.b64encode(hashlib.sha256(der).digest()).decode("ascii")
    return cert_pem, key_pem, cert_hash_b64


class MoqWebTransportServer:
    """Optional real HTTP/3 WebTransport server (`aioquic`) bridging live NMR2.5 tracks & steering.

    Runs in a dedicated background asyncio thread alongside `player.py`'s HTTP server.
    Each live chunk's Base/Mid/Detail tiers are dispatched over separate WebTransport
    unidirectional streams, and client steering datagrams invoke `on_steer(dgram)`.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 4433,
        certfile: str | None = None,
        keyfile: str | None = None,
        on_steer: Callable[[MoqSteeringDatagram], dict[str, Any] | None] | None = None,
    ) -> None:
        if not moq_quic_available():
            raise RuntimeError("MoqWebTransportServer requires optional 'aioquic' package")
        self.host = host
        self.port = int(port)
        self.certfile = certfile
        self.keyfile = keyfile
        self.on_steer = on_steer
        self.cert_hash_b64: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_event: asyncio.Event | None = None
        self._sessions: set[Any] = set()
        self._init_object: bytes | None = None
        self._running = False

    @property
    def url(self) -> str:
        return f"https://{self.host}:{self.port}/moq"

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> dict[str, Any]:
        """Start the QUIC/WebTransport server in a daemon thread and return connection metadata."""
        if self._running:
            return self.transport_info()
        ready = threading.Event()
        err_box: list[BaseException] = []

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._stop_event = asyncio.Event()
            try:
                loop.run_until_complete(self._serve_async(ready))
            except BaseException as exc:
                err_box.append(exc)
                ready.set()
            finally:
                self._running = False
                loop.close()

        self._thread = threading.Thread(target=_runner, name="nmr-moq-wt", daemon=True)
        self._thread.start()
        ready.wait(timeout=10.0)
        if err_box:
            raise RuntimeError(f"Failed to start WebTransport server: {err_box[0]}") from err_box[0]
        return self.transport_info()

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def transport_info(self) -> dict[str, Any]:
        return {
            "moq_available": self._running,
            "moq_url": self.url if self._running else None,
            "cert_hash_b64": self.cert_hash_b64,
        }

    def publish_init(self, init_bytes: bytes) -> None:
        """Cache and broadcast a live-init control object to connected WebTransport sessions."""
        obj = pack_moq_object(
            track_id=MOQ_TRACK_CONTROL,
            subtype=MOQ_CTRL_INIT,
            group_id=0,
            object_id=0,
            payload=init_bytes,
        )
        self._init_object = obj
        self._broadcast_raw(obj)

    def publish_chunk(
        self,
        chunk_bytes: bytes,
        *,
        group_id: int,
        object_id: int,
        channels: int = 16,
    ) -> None:
        """Split and fan out a progressive NMR2.5 chunk across Tier 0/1/2 WebTransport streams."""
        for obj in pack_chunk_moq_objects(
            chunk_bytes, group_id=group_id, object_id=object_id, channels=channels
        ):
            self._broadcast_raw(obj)

    def publish_control(self, subtype: int, body: dict[str, Any], *, group_id: int = 0, object_id: int = 0) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
        obj = pack_moq_object(
            track_id=MOQ_TRACK_CONTROL,
            subtype=subtype,
            group_id=group_id,
            object_id=object_id,
            payload=payload,
        )
        self._broadcast_raw(obj)

    def _broadcast_raw(self, raw_obj: bytes) -> None:
        if not self._running or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._broadcast_on_loop, raw_obj)

    def _broadcast_on_loop(self, raw_obj: bytes) -> None:
        for proto in list(self._sessions):
            try:
                proto.send_moq_object(raw_obj)
            except Exception:
                self._sessions.discard(proto)

    async def _serve_async(self, ready: threading.Event) -> None:
        import tempfile
        from pathlib import Path
        from aioquic.asyncio import QuicConnectionProtocol, serve
        from aioquic.h3.connection import H3_ALPN, H3Connection
        from aioquic.h3.events import DatagramReceived, HeadersReceived, WebTransportStreamDataReceived
        from aioquic.quic.configuration import QuicConfiguration

        config = QuicConfiguration(alpn_protocols=H3_ALPN, is_client=False, max_datagram_frame_size=65536)
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        try:
            if self.certfile and self.keyfile:
                config.load_cert_chain(self.certfile, self.keyfile)
            else:
                cert_pem, key_pem, cert_hash_b64 = _generate_dev_self_signed_cert()
                self.cert_hash_b64 = cert_hash_b64
                tmp_dir = tempfile.TemporaryDirectory(prefix="nmr_moq_cert_")
                cpath = Path(tmp_dir.name) / "cert.pem"
                kpath = Path(tmp_dir.name) / "key.pem"
                cpath.write_bytes(cert_pem)
                kpath.write_bytes(key_pem)
                config.load_cert_chain(str(cpath), str(kpath))

            outer = self

            class _NmrWebTransportProtocol(QuicConnectionProtocol):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    super().__init__(*args, **kwargs)
                    self._h3 = H3Connection(self._quic, enable_webtransport=True)
                    self._session_id: int | None = None
                    self._seq_tracker = SteeringSeqTracker()

                def quic_event_received(self, event: Any) -> None:
                    for h3_ev in self._h3.handle_event(event):
                        if isinstance(h3_ev, HeadersReceived):
                            hdrs = dict(h3_ev.headers)
                            if hdrs.get(b":method") == b"CONNECT" and hdrs.get(b":protocol") == b"webtransport":
                                self._session_id = h3_ev.stream_id
                                self._h3.send_headers(
                                    stream_id=h3_ev.stream_id,
                                    headers=[(b":status", b"200"), (b"sec-webtransport-http3-draft", b"draft02")],
                                )
                                outer._sessions.add(self)
                                if outer._init_object is not None:
                                    self.send_moq_object(outer._init_object)
                                self.transmit()
                        elif isinstance(h3_ev, DatagramReceived):
                            self._handle_datagram(h3_ev.data)
                        elif isinstance(h3_ev, WebTransportStreamDataReceived):
                            # Client unidirectional control/steer streams accepted identically
                            try:
                                self._handle_datagram(h3_ev.data)
                            except Exception:
                                pass

                def _handle_datagram(self, data: bytes) -> None:
                    try:
                        dgram = unpack_steer_datagram(data)
                    except ValueError:
                        return
                    if not self._seq_tracker.accept(dgram):
                        return
                    ack_body: dict[str, Any] = {
                        "seq": dgram.seq,
                        "msg_type": dgram.msg_type,
                        "client_ts_us": dgram.client_ts_us,
                    }
                    if outer.on_steer is not None:
                        extra = outer.on_steer(dgram)
                        if isinstance(extra, dict):
                            ack_body.update(extra)
                    ack_obj = pack_moq_object(
                        track_id=MOQ_TRACK_CONTROL,
                        subtype=MOQ_CTRL_STEER_ACK,
                        group_id=0,
                        object_id=dgram.seq,
                        payload=json.dumps(ack_body, separators=(",", ":")).encode("utf-8"),
                    )
                    self.send_moq_object(ack_obj)

                def send_moq_object(self, raw_obj: bytes) -> None:
                    if self._session_id is None:
                        return
                    sid = self._h3.create_webtransport_stream(self._session_id, is_unidirectional=True)
                    self._quic.send_stream_data(sid, raw_obj, end_stream=True)
                    self.transmit()

                def connection_lost(self, exc: Exception | None) -> None:
                    outer._sessions.discard(self)
                    super().connection_lost(exc)

            server = await serve(
                self.host,
                self.port,
                configuration=config,
                create_protocol=_NmrWebTransportProtocol,
            )
            self._running = True
            ready.set()
            assert self._stop_event is not None
            await self._stop_event.wait()
            server.close()
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
