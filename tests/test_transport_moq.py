"""Unit, reassembly, live-decode, and Python<->JS wire-parity tests for WebTransport/MoQ transport."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nmr_live._transport_moq import (
    MOQ_CTRL_INIT,
    MOQ_DGRAM_CAMERA_ACTION,
    MOQ_DGRAM_PING,
    MOQ_DGRAM_PROMPT_STEER,
    MOQ_DGRAM_TIER_CAP,
    MOQ_TRACK_CONTROL,
    MOQ_TRACK_TIER0_BASE,
    MOQ_TRACK_TIER1_MID,
    MOQ_TRACK_TIER2_DETAIL,
    MoqChunkReassembler,
    SteeringSeqTracker,
    pack_chunk_moq_objects,
    pack_moq_object,
    pack_steer_datagram,
    split_chunk_progressive_tracks,
    unpack_moq_object,
    unpack_steer_datagram,
)
from nmr_live.codec import Nmr2LivePacker, Nmr2LiveUnpacker, truncate_chunk_tier


def test_moq_wire_framing_validation_and_zero_duplication_split():
    # 1. Object and steering datagram roundtrip + strict fail-closed validation
    raw_obj = pack_moq_object(
        track_id=MOQ_TRACK_CONTROL,
        subtype=MOQ_CTRL_INIT,
        group_id=3,
        object_id=9,
        payload=b"\x02\x05\x10\x7f",
    )
    parsed = unpack_moq_object(raw_obj)
    assert parsed.track_id == MOQ_TRACK_CONTROL
    assert parsed.subtype == MOQ_CTRL_INIT
    assert parsed.group_id == 3
    assert parsed.object_id == 9
    assert parsed.payload == b"\x02\x05\x10\x7f"
    assert parsed.urgency == 0 and not parsed.droppable

    for bad_obj in (
        raw_obj[:10],
        bytes([0x99]) + raw_obj[1:],
        bytes([raw_obj[0], 0x09]) + raw_obj[2:],
        raw_obj[:-1],
        raw_obj + b"\x00",
    ):
        with pytest.raises(ValueError):
            unpack_moq_object(bad_obj)

    raw_dg = pack_steer_datagram(
        MOQ_DGRAM_PROMPT_STEER,
        {"prompt": "sunset over alpine lake", "transition_blocks": 2},
        seq=7,
        client_ts_us=123456789,
    )
    dg = unpack_steer_datagram(raw_dg)
    assert dg.msg_type == MOQ_DGRAM_PROMPT_STEER
    assert dg.seq == 7
    assert dg.client_ts_us == 123456789
    assert dg.body == {"prompt": "sunset over alpine lake", "transition_blocks": 2}

    for bad_dg in (
        raw_dg[:8],
        bytes([0x01]) + raw_dg[1:],
        bytes([raw_dg[0], 0x99]) + raw_dg[2:],
        raw_dg[:2] + b"\x00\x01" + raw_dg[4:],
        raw_dg[:16] + b"[1,2,3]",
    ):
        with pytest.raises(ValueError):
            unpack_steer_datagram(bad_dg)

    # 2. Zero-duplication split of real NMR2.5 progressive chunks & non-progressive pass-through
    rng = np.random.default_rng(202632)
    z = rng.normal(0.0, 0.8, size=(1, 16, 4, 32, 48)).astype(np.float32)

    p_prog = Nmr2LivePacker(rgb_size=(384, 256), quality=5, progressive=True)
    prog_blobs = p_prog.push_block(z)
    for b in prog_blobs:
        tracks = split_chunk_progressive_tracks(b, channels=16)
        assert tracks.is_progressive
        assert tracks.tier0_base and tracks.tier1_mid and tracks.tier2_detail
        assert tracks.total_bytes == len(b)
        assert tracks.tier0_base + tracks.tier1_mid + tracks.tier2_detail == b
        assert tracks.tier0_base == truncate_chunk_tier(b, 0, channels=16)
        assert tracks.tier0_base + tracks.tier1_mid == truncate_chunk_tier(b, 1, channels=16)

    p_std = Nmr2LivePacker(rgb_size=(384, 256), quality=3, progressive=False)
    std_blobs = p_std.push_block(z)
    for b in std_blobs:
        tracks = split_chunk_progressive_tracks(b, channels=16)
        assert not tracks.is_progressive
        assert tracks.tier0_base == b and tracks.tier1_mid == b"" and tracks.tier2_detail == b""


def test_moq_reassembler_tier_drops_and_live_decode_parity():
    rng = np.random.default_rng(20263202)
    z = rng.normal(0.0, 0.75, size=(1, 16, 5, 32, 48)).astype(np.float32)
    packer = Nmr2LivePacker(rgb_size=(384, 256), quality=5, progressive=True)
    blobs = packer.push_block(z)
    init_bytes = packer.stream_init_bytes()

    reasm = MoqChunkReassembler(tier_wait_ms=20.0, target_max_tier=2)
    unp = Nmr2LiveUnpacker(init_bytes)
    unp_ref = Nmr2LiveUnpacker(init_bytes)

    # Chunk 0: all 3 tiers arrive out-of-order (T2, T0, T1) -> immediate Full emit
    objs0 = [unpack_moq_object(x) for x in pack_chunk_moq_objects(blobs[0], group_id=0, object_id=0)]
    assert reasm.ingest(objs0[2], now_ms=10.0) is None
    assert reasm.ingest(objs0[0], now_ms=12.0) is None
    rec0 = reasm.ingest(objs0[1], now_ms=15.0)
    assert rec0 is not None and rec0.delivered_tier == 2 and rec0.dropped_tiers == ()
    assert rec0.chunk_bytes == blobs[0]
    assert np.array_equal(unp.decode_chunk(rec0.chunk_bytes), unp_ref.decode_chunk(blobs[0]))

    # Chunk 1: Tier 2 dropped under congestion -> deadline emits Tier 0+1
    objs1 = [unpack_moq_object(x) for x in pack_chunk_moq_objects(blobs[1], group_id=0, object_id=1)]
    assert reasm.ingest(objs1[0], now_ms=100.0) is None
    assert reasm.ingest(objs1[1], now_ms=105.0) is None
    assert reasm.flush_ready(now_ms=115.0) == []
    ready1 = reasm.flush_ready(now_ms=125.0)
    assert len(ready1) == 1 and ready1[0].delivered_tier == 1 and ready1[0].dropped_tiers == (2,)
    assert np.all(np.isfinite(unp.decode_chunk(ready1[0].chunk_bytes)))
    # Late arrival of Tier 2 after emission is safely discarded
    assert reasm.ingest(objs1[2], now_ms=140.0) is None
    assert reasm.late_or_orphaned_objects == 1

    # Chunk 2: Tier 1 dropped while Tier 2 arrived -> emits contiguous Tier 0, discards orphaned T2
    objs2 = [unpack_moq_object(x) for x in pack_chunk_moq_objects(blobs[2], group_id=0, object_id=2)]
    assert reasm.ingest(objs2[0], now_ms=200.0) is None
    assert reasm.ingest(objs2[2], now_ms=203.0) is None
    ready2 = reasm.flush_ready(now_ms=225.0)
    assert len(ready2) == 1 and ready2[0].delivered_tier == 0 and ready2[0].dropped_tiers == (1, 2)
    assert reasm.late_or_orphaned_objects == 2
    assert np.all(np.isfinite(unp.decode_chunk(ready2[0].chunk_bytes)))

    # Chunk 3: bandwidth recovers -> Full Tier 2 decode succeeds cleanly
    objs3 = [unpack_moq_object(x) for x in pack_chunk_moq_objects(blobs[3], group_id=1, object_id=3)]
    assert reasm.ingest(objs3[0], now_ms=300.0) is None
    assert reasm.ingest(objs3[1], now_ms=302.0) is None
    rec3 = reasm.ingest(objs3[2], now_ms=304.0)
    assert rec3 is not None and rec3.delivered_tier == 2
    assert np.all(np.isfinite(unp.decode_chunk(rec3.chunk_bytes)))
    assert reasm.tier_counts == {0: 1, 1: 1, 2: 2}


def test_moq_steering_seq_tracker_and_runtime_state_integration(tmp_path: Path, monkeypatch):
    import nmr_live.player as player_mod

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *_a, **_kw: object())
    state = player_mod._RuntimeState(tmp_path)
    info = state.live_transport_info()
    assert info["http_nmrl_url"] == "/api/live/stream/nmrl"
    assert info["http_steer_url"] == "/api/live/steer"
    assert info["progressive_klt"] is True
    assert info["moq_available"] is False

    # Latest-wins steering sequence tracker
    tracker = SteeringSeqTracker()
    dg1 = unpack_steer_datagram(pack_steer_datagram(MOQ_DGRAM_PROMPT_STEER, {"prompt": "rain"}, seq=1))
    dg3 = unpack_steer_datagram(pack_steer_datagram(MOQ_DGRAM_CAMERA_ACTION, {"dx": 0.4, "zoom": 1.1}, seq=3))
    dg2_late = unpack_steer_datagram(pack_steer_datagram(MOQ_DGRAM_PROMPT_STEER, {"prompt": "old"}, seq=2))
    assert tracker.accept(dg1) is True
    assert tracker.accept(dg3) is True
    assert tracker.accept(dg2_late) is False
    assert tracker.dropped_out_of_order == 1
    assert tracker.latest_camera == {"dx": 0.4, "zoom": 1.1}

    # RuntimeState datagram dispatch while live session is active
    state.live_state["active"] = True
    res_prompt = state.handle_moq_steer_datagram(dg1)
    assert res_prompt["status"] == "queued" and state.live_state["pending_prompt"] == "rain"
    res_cam = state.handle_moq_steer_datagram(dg3)
    assert res_cam["status"] == "queued" and state.live_state["pending_action"] == {"dx": 0.4, "zoom": 1.1}
    dg_cap = unpack_steer_datagram(pack_steer_datagram(MOQ_DGRAM_TIER_CAP, {"max_tier": 1}, seq=4))
    assert state.handle_moq_steer_datagram(dg_cap) == {"status": "ok", "max_tier": 1}
    assert state.live_state["client_max_tier"] == 1
    dg_ping = unpack_steer_datagram(pack_steer_datagram(MOQ_DGRAM_PING, {}, seq=5))
    assert state.handle_moq_steer_datagram(dg_ping) == {"pong": True}


def test_moq_python_js_wire_parity():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[1]
    py_obj = pack_moq_object(
        track_id=MOQ_TRACK_TIER1_MID,
        subtype=1,
        group_id=42,
        object_id=109,
        payload=b"\x03\x01hello-moq",
    )
    py_dg = pack_steer_datagram(
        MOQ_DGRAM_CAMERA_ACTION,
        {"dx": 0.25, "dy": -0.5},
        seq=17,
        client_ts_us=9876543210,
    )
    js = r"""
    import {
      packMoqObject, unpackMoqObject, packSteerDatagram, unpackSteerDatagram,
    } from './web/src/transport_moq.js';
    const [objHex, dgHex] = JSON.parse(process.argv[1]);
    const obj = unpackMoqObject(Buffer.from(objHex, 'hex'));
    const dg = unpackSteerDatagram(Buffer.from(dgHex, 'hex'));
    const reObj = packMoqObject({
      trackId: obj.trackId, subtype: obj.subtype, groupId: obj.groupId,
      objectId: obj.objectId, payload: obj.payload,
    });
    const reDg = packSteerDatagram(dg.msgType, dg.body, {seq: dg.seq, clientTsUs: dg.clientTsUs});
    console.log(JSON.stringify({
      objHex: Buffer.from(reObj).toString('hex'),
      dgHex: Buffer.from(reDg).toString('hex'),
      trackId: obj.trackId, groupId: obj.groupId, objectId: obj.objectId,
      msgType: dg.msgType, seq: dg.seq, body: dg.body,
    }));
    """
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js, json.dumps([py_obj.hex(), py_dg.hex()])],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert bytes.fromhex(out["objHex"]) == py_obj
    assert out["trackId"] == MOQ_TRACK_TIER1_MID
    assert out["groupId"] == 42 and out["objectId"] == 109
    # Verify Python unpacks JS-repacked steering datagram identically
    dg_rt = unpack_steer_datagram(bytes.fromhex(out["dgHex"]))
    assert dg_rt.msg_type == MOQ_DGRAM_CAMERA_ACTION
    assert dg_rt.seq == 17 and dg_rt.client_ts_us == 9876543210
    assert dg_rt.body == {"dx": 0.25, "dy": -0.5}
