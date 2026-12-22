"""Runtime state, LRU caches, singleflight thumbnail decoding, and live worker orchestration for the studio player."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, MutableMapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nmr_live._player_streaming import (
    _clamp_quality,
    _encode_frame_batch,
    _live_event_payload_bytes,
    _load_decoder_state,
    _player_attr,
    _safe_error_message,
    _save_decoder_state,
    _stream_summary,
)
from nmr_live.benchmarks import _atomic_write_text, benchmark_directory, benchmark_stream_vs_pixel_codecs
from nmr_live.codec import (
    Nmr2LivePacker,
    open_nmrl_chunks_from_file,
    pack_nmrl,
    read_nmrl_header_from_file,
    unpack_nmrl,
)
import nmr_live.decoders_mlx as _decoders_mlx
import nmr_live.enhancer_mlx as _enhancer_mlx
from nmr_live.decoders_mlx import (
    DECODER_BACKENDS,
    DEFAULT_DECODER,
    LIGHTTAEW2_1_V2_SHA256,
    create_mlx_decoder,
    ensure_lightvae_files,
    serialize_lighttae_weights_fp16,
)
from nmr_live.enhancer_mlx import DEFAULT_ENHANCER, create_mlx_enhancer, normalize_enhancer_mode
from nmr_live.paths import LIGHTVAE_CACHE_DIR, PKG_ROOT

PREFERRED_DEFAULT_STREAM = "bioluminescent_waves.nmrl"
DEFAULT_REPACK_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_REPACK_CACHE_MAX_ENTRIES = 32
DEFAULT_THUMB_CACHE_MAX_ENTRIES = 128
DEFAULT_THUMB_CACHE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_LIVE_EVENT_MAX_BLOCKS = 4
DEFAULT_LIVE_EVENT_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_LIVE_BLOCK_YIELD_S = 0.001


_MISSING = object()


class _ModelInflight:
    """Singleflight coordination record for concurrent on-demand model loads."""

    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = _MISSING
        self.error: BaseException | None = None


def _compute_etag(raw: bytes) -> str:
    return f'"{hashlib.sha256(raw).hexdigest()[:32]}"'


def _slugify_prompt(prompt: str, *, max_len: int, default: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in prompt.lower())[:max_len].strip("_") or default


class _RuntimeState:
    def __init__(
        self,
        target: Path,
        *,
        default_decoder: str = DEFAULT_DECODER,
        repack_cache_max_bytes: int = DEFAULT_REPACK_CACHE_MAX_BYTES,
        repack_cache_max_entries: int = DEFAULT_REPACK_CACHE_MAX_ENTRIES,
        thumb_cache_max_entries: int = DEFAULT_THUMB_CACHE_MAX_ENTRIES,
        thumb_cache_max_bytes: int = DEFAULT_THUMB_CACHE_MAX_BYTES,
        live_event_max_blocks: int = DEFAULT_LIVE_EVENT_MAX_BLOCKS,
        live_event_max_bytes: int = DEFAULT_LIVE_EVENT_MAX_BYTES,
        live_block_yield_s: float = DEFAULT_LIVE_BLOCK_YIELD_S,
        moq_server: Any | None = None,
    ) -> None:
        create_decoder = _player_attr("create_mlx_decoder", create_mlx_decoder)
        self.stream_dir = target if target.is_dir() else target.parent
        self.default_file = None if target.is_dir() else target.name
        self.default_decoder = default_decoder
        self.mlx_lock = threading.Lock()
        self.cache_lock = threading.Lock()
        self.bench_lock = threading.Lock()
        self.decoders: dict[str, Any] = {default_decoder: create_decoder(default_decoder, dtype="float16")}
        self.enhancers: dict[str, Any] = {}
        self._decoder_inflight: dict[str, _ModelInflight] = {}
        self._enhancer_inflight: dict[str, _ModelInflight] = {}
        self.repack_cache: OrderedDict[tuple[str, int, int, int, int | None], bytes] = OrderedDict()
        self.thumb_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        self._thumb_inflight: dict[tuple[str, int, int], threading.Event] = {}
        self.static_cache: dict[tuple[str, int, int], tuple[bytes, bytes | None, str]] = {}
        self.summary_cache: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
        self.lighttae_weights_cache: tuple[bytes, str] | None = None
        self.lighttae_onnx_cache: tuple[bytes, str] | None = None
        self.lighttae_onnx_path: Path | None = None
        self.lighttae_int8_cache: tuple[bytes, str] | None = None
        self.lighttae_int8_path: Path | None = None
        self.repack_cache_max_bytes = max(0, int(repack_cache_max_bytes))
        self.repack_cache_max_entries = max(0, int(repack_cache_max_entries))
        self.thumb_cache_max_entries = max(0, int(thumb_cache_max_entries))
        self.thumb_cache_max_bytes = max(0, int(thumb_cache_max_bytes))
        self.live_event_max_blocks = max(1, int(live_event_max_blocks))
        self.live_event_max_bytes = max(0, int(live_event_max_bytes))
        self.live_block_yield_s = max(0.0, float(live_block_yield_s))
        self.benchmarks_cache: dict[str, Any] | None = None
        self.benchmarks_mtime_ns: int = 0
        self.jobs: dict[str, dict[str, Any]] = {}
        self.live_cond = threading.Condition()
        self._live_base_cursor: int = 0
        self._live_event_bytes: int = 0
        self._live_subscribers: dict[int, int] = {}
        self._live_next_sub_id: int = 0
        self._live_session_id: int = 0
        self.moq_server: Any | None = moq_server
        self.live_state: dict[str, Any] = {
            "active": False,
            "status": "idle",
            "prompt": "",
            "pending_prompt": None,
            "pending_transition_blocks": 2,
            "pending_action": None,
            "client_max_tier": 2,
            "stop_requested": False,
            "blocks_done": 0,
            "total_wire_bytes": 0,
            "n_rgb_frames": 0,
            "out_name": "",
            "message": "Ready",
            "nmrl_init_bytes": None,
            "events": deque(),
        }

    def _register_live_subscriber_locked(self, cursor: int) -> int:
        sub_id = self._live_next_sub_id
        self._live_next_sub_id += 1
        self._live_subscribers[sub_id] = max(self._live_base_cursor, int(cursor))
        return sub_id

    def _advance_live_subscriber_locked(self, sub_id: int, cursor: int) -> None:
        if sub_id in self._live_subscribers:
            self._live_subscribers[sub_id] = max(self._live_subscribers[sub_id], int(cursor))
            self._evict_live_events_locked()

    def _unregister_live_subscriber_locked(self, sub_id: int) -> None:
        self._live_subscribers.pop(sub_id, None)
        self._evict_live_events_locked()

    def _append_live_event_locked(self, ev: dict[str, Any]) -> None:
        events = self.live_state["events"]
        if not isinstance(events, deque):
            events = deque(events)
            self.live_state["events"] = events
            self._live_event_bytes = sum(_live_event_payload_bytes(e) for e in events)
        events.append(ev)
        self._live_event_bytes += _live_event_payload_bytes(ev)
        self._evict_live_events_locked()

    def _evict_live_events_locked(self) -> None:
        events = self.live_state["events"]
        if not isinstance(events, deque):
            return

        # 1. Evict block events already consumed by all active subscribers.
        if self._live_subscribers:
            min_sub_cursor = min(self._live_subscribers.values())
            while (
                events
                and self._live_base_cursor < min_sub_cursor
                and events[0].get("type", "block") not in ("done", "error")
            ):
                evicted = events.popleft()
                self._live_base_cursor += 1
                self._live_event_bytes -= _live_event_payload_bytes(evicted)

        # 2. Enforce configured block-count and byte-size ring buffer caps.
        has_terminal = bool(events and events[-1].get("type") in ("done", "error"))
        block_count = len(events) - (1 if has_terminal else 0)
        while (
            events
            and events[0].get("type", "block") not in ("done", "error")
            and (
                block_count > self.live_event_max_blocks
                or self._live_event_bytes > self.live_event_max_bytes
            )
        ):
            if block_count == 1 and self._live_event_bytes > self.live_event_max_bytes:
                old = events[0]
                self._live_event_bytes -= _live_event_payload_bytes(old)
                events[0] = {k: v for k, v in old.items() if k not in ("frame_bytes", "nmrl_chunks")}
                break
            evicted = events.popleft()
            self._live_base_cursor += 1
            self._live_event_bytes -= _live_event_payload_bytes(evicted)
            block_count -= 1

        # 3. Once inactive with no connected subscribers, retain only terminal done/error metadata.
        if not self.live_state["active"] and not self._live_subscribers:
            while events and events[0].get("type", "block") not in ("done", "error"):
                evicted = events.popleft()
                self._live_base_cursor += 1
                self._live_event_bytes -= _live_event_payload_bytes(evicted)

        if self._live_event_bytes < 0:
            self._live_event_bytes = 0

    def _get_or_load_model(
        self,
        key: str,
        cache: dict[str, Any],
        inflight_map: dict[str, _ModelInflight],
        prepare_fn: Callable[[], Any],
        finalize_fn: Callable[[Any], Any] | None,
    ) -> Any:
        """Resolve a cached model with per-key singleflight deduplication.

        Runs CPU downloads/weight preparation outside both ``cache_lock`` and ``mlx_lock``,
        acquires ``mlx_lock`` only for MLX finalization, and never holds ``cache_lock``
        while waiting on an inflight event or acquiring ``mlx_lock``.
        """
        while True:
            with self.cache_lock:
                if key in cache:
                    return cache[key]
                inflight = inflight_map.get(key)
                if inflight is None:
                    inflight = _ModelInflight()
                    inflight_map[key] = inflight
                    is_leader = True
                else:
                    is_leader = False

            if not is_leader:
                inflight.event.wait()
                if inflight.error is not None:
                    raise inflight.error
                if inflight.result is not _MISSING:
                    return inflight.result
                continue

            try:
                prepared = prepare_fn()
                if finalize_fn is not None:
                    with self.mlx_lock:
                        model = finalize_fn(prepared)
                else:
                    model = prepared
                with self.cache_lock:
                    cache[key] = model
                inflight.result = model
                return model
            except BaseException as exc:
                inflight.error = exc
                raise
            finally:
                with self.cache_lock:
                    if inflight_map.get(key) is inflight:
                        inflight_map.pop(key, None)
                inflight.event.set()

    def get_decoder(self, name: str | None) -> tuple[str, Any]:
        key = (name or self.default_decoder).strip().lower()
        if key not in DECODER_BACKENDS:
            key = self.default_decoder
        create_decoder = _player_attr("create_mlx_decoder", create_mlx_decoder)
        if create_decoder is create_mlx_decoder:
            model = self._get_or_load_model(
                key,
                self.decoders,
                self._decoder_inflight,
                lambda: _decoders_mlx.prepare_mlx_decoder(key, dtype="float16"),
                _decoders_mlx.finalize_mlx_decoder,
            )
        else:
            model = self._get_or_load_model(
                key,
                self.decoders,
                self._decoder_inflight,
                lambda: create_decoder(key, dtype="float16"),
                None,
            )
        return key, model

    def get_enhancer(self, mode: str | None) -> tuple[str, Any | None]:
        try:
            key = normalize_enhancer_mode(mode)
        except ValueError:
            key = "off"
        if key == "off":
            return "off", None
        create_enhancer = _player_attr("create_mlx_enhancer", create_mlx_enhancer)
        if create_enhancer is create_mlx_enhancer:
            if key == "fast":
                model = self._get_or_load_model(
                    key,
                    self.enhancers,
                    self._enhancer_inflight,
                    lambda: _enhancer_mlx.finalize_mlx_enhancer(_enhancer_mlx.prepare_mlx_enhancer(key)),
                    None,
                )
            else:
                model = self._get_or_load_model(
                    key,
                    self.enhancers,
                    self._enhancer_inflight,
                    lambda: _enhancer_mlx.prepare_mlx_enhancer(key),
                    _enhancer_mlx.finalize_mlx_enhancer,
                )
        else:
            model = self._get_or_load_model(
                key,
                self.enhancers,
                self._enhancer_inflight,
                lambda: create_enhancer(key),
                None,
            )
        return key, model

    @staticmethod
    def _prune_cache_keys_locked(cache: MutableMapping[Any, Any], predicate: Callable[[Any], bool]) -> None:
        for ck in [k for k in cache if predicate(k)]:
            cache.pop(ck, None)

    @staticmethod
    def _get_lru_locked(cache: OrderedDict[Any, Any], key: Any) -> Any:
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
        return cached

    def _get_lru(self, cache: OrderedDict[Any, Any], key: Any) -> Any:
        with self.cache_lock:
            return self._get_lru_locked(cache, key)

    def _put_lru_bytes_cache(
        self,
        cache: OrderedDict[Any, bytes],
        key: Any,
        value: bytes,
        *,
        max_entries: int,
        max_bytes: int,
        stale_predicate: Callable[[Any], bool],
    ) -> None:
        if max_entries <= 0 or len(value) > max_bytes:
            return
        with self.cache_lock:
            self._prune_cache_keys_locked(cache, stale_predicate)
            cache[key] = value
            cache.move_to_end(key)
            total_bytes = sum(len(v) for v in cache.values())
            while cache and (len(cache) > max_entries or total_bytes > max_bytes):
                _, evicted = cache.popitem(last=False)
                total_bytes -= len(evicted)

    def _invalidate_clip(self, name: str) -> None:
        safe_name = Path(name).name
        with self.cache_lock:
            for cache in (self.thumb_cache, self.repack_cache, self.summary_cache):
                self._prune_cache_keys_locked(cache, lambda k: k[0] == safe_name)

    def list_streams(self) -> list[dict[str, Any]]:
        eff_default = self.default_file or (
            PREFERRED_DEFAULT_STREAM if (self.stream_dir / PREFERRED_DEFAULT_STREAM).is_file() else None
        )
        entries: list[tuple[Path, os.stat_result]] = []
        for p in self.stream_dir.glob("*.nmrl"):
            try:
                entries.append((p, p.stat()))
            except OSError:
                continue
        if eff_default:
            entries.sort(key=lambda item: (0 if item[0].name == eff_default else 1, -item[1].st_mtime_ns))
        else:
            entries.sort(key=lambda item: item[1].st_mtime_ns, reverse=True)

        active_keys: set[tuple[str, int, int]] = set()
        items: list[dict[str, Any]] = []
        for p, st in entries:
            skey = (p.name, int(st.st_size), int(st.st_mtime_ns))
            active_keys.add(skey)
            cached = self._get_lru(self.summary_cache, skey)
            if cached is not None:
                has_ref = p.with_suffix(".ref.npz").is_file()
                summary = dict(cached)
                summary["has_ref"] = has_ref
                summary["max_quality"] = 5 if has_ref else summary["native_quality"]
                summary["is_default"] = p.name == eff_default
                items.append(summary)
                continue
            try:
                summary = _stream_summary(p, stat_res=st, default_file=eff_default)
            except Exception:
                continue
            with self.cache_lock:
                self._prune_cache_keys_locked(
                    self.summary_cache,
                    lambda k, name=p.name, key=skey: k[0] == name and k != key,
                )
                self.summary_cache[skey] = dict(summary)
                self.summary_cache.move_to_end(skey)
            items.append(summary)

        with self.cache_lock:
            self._prune_cache_keys_locked(self.summary_cache, lambda k: k not in active_keys)
        return items

    def get_static_asset(self, asset: Path, *, compressible: bool = True) -> tuple[bytes, bytes | None, str]:
        compute_etag = _player_attr("_compute_etag", _compute_etag)
        st = asset.stat()
        asset_key = str(asset)
        cache_key = (asset_key, int(st.st_size), int(st.st_mtime_ns))
        with self.cache_lock:
            cached = self.static_cache.get(cache_key)
            if cached is not None:
                return cached
        raw = asset.read_bytes()
        gz = gzip.compress(raw, compresslevel=6) if compressible else None
        etag = compute_etag(raw)
        entry = (raw, gz, etag)
        with self.cache_lock:
            self._prune_cache_keys_locked(self.static_cache, lambda k: k[0] == asset_key and k != cache_key)
            self.static_cache[cache_key] = entry
        return entry

    def get_thumbnail_jpeg(self, name: str) -> bytes:
        cv2_mod = _player_attr("cv2", cv2)
        np_mod = _player_attr("np", np)
        safe_name = Path(name).name
        p = self.stream_dir / safe_name
        if not p.is_file():
            raise FileNotFoundError(safe_name)
        st = p.stat()
        cache_key = (safe_name, int(st.st_size), int(st.st_mtime_ns))
        while True:
            with self.cache_lock:
                cached = self._get_lru_locked(self.thumb_cache, cache_key)
                if cached is not None:
                    return cached
                inflight = self._thumb_inflight.get(cache_key)
                if inflight is None:
                    inflight = threading.Event()
                    self._thumb_inflight[cache_key] = inflight
                    is_leader = True
                else:
                    is_leader = False

            if not is_leader:
                inflight.wait()
                cached = self._get_lru(self.thumb_cache, cache_key)
                if cached is not None:
                    return cached
                continue

            try:
                with self.cache_lock:
                    self._prune_cache_keys_locked(self.thumb_cache, lambda k: k[0] == safe_name)
                _, dec = self.get_decoder(self.default_decoder)
                picked_rgb: np.ndarray | None = None
                dec_state: Any = None
                with open_nmrl_chunks_from_file(p) as (hdr, chunk_iter):
                    for _, z_chunk in chunk_iter:
                        with self.mlx_lock:
                            _load_decoder_state(dec, dec_state)
                            rgb = dec.decode_chunk(z_chunk)
                            if rgb.shape[0] > 0:
                                picked_rgb = rgb[-1]
                                break
                            dec_state = _save_decoder_state(dec)
                if picked_rgb is None:
                    picked_rgb = np_mod.zeros((hdr.rgb_height, hdr.rgb_width, 3), dtype=np_mod.uint8)
                th_w = 384
                th_h = max(16, int(round(picked_rgb.shape[0] * th_w / max(1, picked_rgb.shape[1]))))
                bgr = cv2_mod.cvtColor(picked_rgb, cv2_mod.COLOR_RGB2BGR)
                bgr_small = cv2_mod.resize(bgr, (th_w, th_h), interpolation=cv2_mod.INTER_AREA)
                ok, buf = cv2_mod.imencode(".jpg", bgr_small, [int(cv2_mod.IMWRITE_JPEG_QUALITY), 86])
                if not ok:
                    raise RuntimeError("Thumbnail encode failed")
                jpg = buf.tobytes()
                self._put_lru_bytes_cache(
                    self.thumb_cache,
                    cache_key,
                    jpg,
                    max_entries=self.thumb_cache_max_entries,
                    max_bytes=self.thumb_cache_max_bytes,
                    stale_predicate=lambda k: k[0] == safe_name and k != cache_key,
                )
                return jpg
            finally:
                with self.cache_lock:
                    if self._thumb_inflight.get(cache_key) is inflight:
                        self._thumb_inflight.pop(cache_key, None)
                inflight.set()

    def get_stream_bytes(self, name: str, q_override: int | None) -> tuple[bytes, bool, int]:
        """Return `(nmrl_bytes, has_ref, native_quality)` supporting full Q1-Q5 with `.ref.npz` or Q1..native without."""
        read_hdr = _player_attr("read_nmrl_header_from_file", read_nmrl_header_from_file)
        np_mod = _player_attr("np", np)
        p = self.stream_dir / Path(name).name
        if not p.is_file():
            raise FileNotFoundError(name)
        st = p.stat()
        hdr = read_hdr(p)
        ref_path = p.with_suffix(".ref.npz")
        try:
            ref_st = ref_path.stat()
            has_ref = True
            ref_mtime_ns: int | None = int(ref_st.st_mtime_ns)
        except FileNotFoundError:
            has_ref = False
            ref_mtime_ns = None

        if q_override is None or q_override == hdr.quality:
            return p.read_bytes(), has_ref, hdr.quality
        if not has_ref and q_override > hdr.quality:
            # Cannot upsample beyond quantized file without raw latents
            return p.read_bytes(), has_ref, hdr.quality

        ck = (p.name, q_override, int(st.st_size), int(st.st_mtime_ns), ref_mtime_ns)
        cached = self._get_lru(self.repack_cache, ck)
        if cached is not None:
            return cached, has_ref, hdr.quality

        if has_ref:
            latents = np_mod.load(ref_path)["latents"].astype(np_mod.float32)
        else:
            latents, _, _ = unpack_nmrl(p.read_bytes())
        packed = pack_nmrl(
            latents,
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            n_rgb_frames=hdr.n_rgb_frames,
            fps_num=hdr.fps_num,
            fps_den=hdr.fps_den,
            quality=q_override,
            prompt=hdr.prompt,
            metadata=hdr.metadata,
            version=hdr.version,
        )
        self._put_lru_bytes_cache(
            self.repack_cache,
            ck,
            packed,
            max_entries=self.repack_cache_max_entries,
            max_bytes=self.repack_cache_max_bytes,
            stale_predicate=lambda k: k[0] == p.name and k[1] == q_override and k != ck,
        )
        return packed, has_ref, hdr.quality

    def get_lighttae_weights_payload(self, *, layout: str = "OHWI") -> tuple[bytes, str]:
        """Return cached `(payload_bytes, etag)` for decoder-only FP16 LightTAE v2 weights without acquiring `mlx_lock`."""
        with self.cache_lock:
            if self.lighttae_weights_cache is not None and layout == "OHWI":
                return self.lighttae_weights_cache
        ensure_files = _player_attr("ensure_lightvae_files", ensure_lightvae_files)
        lt_path, _ = ensure_files()
        payload = serialize_lighttae_weights_fp16(Path(lt_path), layout=layout)
        etag = f'"{LIGHTTAEW2_1_V2_SHA256[:32]}"'
        if layout == "OHWI":
            with self.cache_lock:
                self.lighttae_weights_cache = (payload, etag)
        return payload, etag

    def get_lighttae_onnx_payload(self) -> tuple[bytes, str]:
        """Return cached `(payload_bytes, etag)` for the FP16 ONNX LightTAE v2 decoder without acquiring `mlx_lock`."""
        with self.cache_lock:
            if self.lighttae_onnx_cache is not None:
                return self.lighttae_onnx_cache

        if self.lighttae_onnx_path is not None:
            candidates = [Path(self.lighttae_onnx_path)]
        else:
            candidates = [
                LIGHTVAE_CACHE_DIR / "lighttae_v2_fp16.onnx",
                PKG_ROOT / "web" / "build" / "lighttae_v2_fp16.onnx",
                PKG_ROOT / "site" / "lighttae_v2_fp16.onnx",
            ]
        onnx_path = next((p for p in candidates if p.is_file()), None)
        if onnx_path is None:
            target = LIGHTVAE_CACHE_DIR / "lighttae_v2_fp16.onnx"
            try:
                ensure_files = _player_attr("ensure_lightvae_files", ensure_lightvae_files)
                lt_path, _ = ensure_files()
                if Path(lt_path).is_file():
                    import importlib.util

                    export_script = PKG_ROOT / "scripts" / "export_lighttae_onnx.py"
                    if export_script.is_file():
                        spec = importlib.util.spec_from_file_location("_nmr_export_lighttae_onnx", export_script)
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            mod.WEIGHTS = Path(lt_path)
                            tmp = target.with_suffix(".onnx.tmp")
                            mod.export(tmp)
                            tmp.replace(target)
                            onnx_path = target
            except Exception:
                onnx_path = None

        if onnx_path is None or not onnx_path.is_file():
            raise FileNotFoundError("LightTAE ONNX model not found")

        payload = onnx_path.read_bytes()
        compute_etag = _player_attr("_compute_etag", _compute_etag)
        etag = compute_etag(payload)
        with self.cache_lock:
            self.lighttae_onnx_cache = (payload, etag)
        return payload, etag

    def get_lighttae_int8_payload(self) -> tuple[bytes, str]:
        """Return cached `(payload_bytes, etag)` for the INT8 native WebGPU LightTAE v2 bundle without acquiring `mlx_lock`."""
        with self.cache_lock:
            if self.lighttae_int8_cache is not None:
                return self.lighttae_int8_cache

        if self.lighttae_int8_path is not None:
            candidates = [Path(self.lighttae_int8_path)]
        else:
            candidates = [
                LIGHTVAE_CACHE_DIR / "lighttae_v2_int8.bin",
                PKG_ROOT / "web" / "build" / "lighttae_v2_int8.bin",
                PKG_ROOT / "site" / "lighttae_v2_int8.bin",
            ]
        int8_path = next((p for p in candidates if p.is_file()), None)
        if int8_path is None:
            target = LIGHTVAE_CACHE_DIR / "lighttae_v2_int8.bin"
            try:
                ensure_files = _player_attr("ensure_lightvae_files", ensure_lightvae_files)
                lt_path, _ = ensure_files()
                if Path(lt_path).is_file():
                    import importlib.util

                    export_script = PKG_ROOT / "scripts" / "export_lighttae_int8.py"
                    if export_script.is_file():
                        spec = importlib.util.spec_from_file_location("_nmr_export_lighttae_int8", export_script)
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            tmp = target.with_suffix(".bin.tmp")
                            mod.export_int8(tmp, Path(lt_path))
                            tmp.replace(target)
                            int8_path = target
            except Exception:
                int8_path = None

        if int8_path is None or not int8_path.is_file():
            raise FileNotFoundError("LightTAE INT8 bundle not found")

        payload = int8_path.read_bytes()
        compute_etag = _player_attr("_compute_etag", _compute_etag)
        etag = compute_etag(payload)
        with self.cache_lock:
            self.lighttae_int8_cache = (payload, etag)
        return payload, etag

    def start_live(
        self,
        *,
        prompt: str,
        width: int = 512,
        height: int = 288,
        quality: int = 3,
        max_blocks: int = 16,
        seed: int = 42,
        precision: str = "auto",
        num_steps: int = 3,
        skip_clean_kv_pass: bool = True,
        decoder_name: str | None = None,
        enhance: str = DEFAULT_ENHANCER,
        progressive: bool = False,
        sparse_attn: str | bool | None = None,
    ) -> dict[str, Any]:
        q_val = _clamp_quality(quality, 3)
        use_progressive = bool(progressive or (self.moq_server is not None and self.moq_server.running))
        with self.live_cond:
            if self.live_state["active"]:
                return {"error": "A live stream is already running"}
            slug = _slugify_prompt(prompt, max_len=22, default="live")
            out_name = f"live_{slug}_{uuid.uuid4().hex[:4]}.nmrl"
            self._live_base_cursor = 0
            self._live_event_bytes = 0
            self._live_subscribers.clear()
            self._live_session_id += 1
            self.live_state = {
                "active": True,
                "status": "running",
                "prompt": prompt,
                "pending_prompt": None,
                "pending_transition_blocks": 2,
                "pending_action": None,
                "client_max_tier": 2,
                "progressive": use_progressive,
                "stop_requested": False,
                "blocks_done": 0,
                "total_wire_bytes": 0,
                "n_rgb_frames": 0,
                "out_name": out_name,
                "message": "Loading AI video model & preparing first scene...",
                "nmrl_init_bytes": None,
                "events": deque(),
            }

        def worker() -> None:
            from nmr_live._transport_moq import (
                MOQ_CTRL_BLOCK_META,
                MOQ_CTRL_DONE,
                MOQ_CTRL_ERROR,
            )
            from nmr_live.causal_wan_mlx import CausalWanMlxStreamer

            np_mod = _player_attr("np", np)
            streamer = None
            steers_log: dict[str, str] = {}
            lat_blocks: list[np.ndarray] = []
            live_dec_state: Any = None
            moq_chunk_seq = 0
            try:
                packer = Nmr2LivePacker(
                    rgb_size=(width, height),
                    fps_num=16,
                    fps_den=1,
                    quality=q_val,
                    prompt=prompt,
                    metadata={"source": "self_forcing_mlx_int8_live"},
                    progressive=use_progressive,
                )
                _, dec = self.get_decoder(decoder_name)
                enh_key, active_enh = self.get_enhancer(enhance)
                with self.mlx_lock:
                    streamer = CausalWanMlxStreamer(
                        prompt=prompt,
                        height=height,
                        width=width,
                        seed=seed,
                        precision=precision,
                        num_steps=int(num_steps),
                        skip_clean_kv_pass=bool(skip_clean_kv_pass),
                        sparse_attn=sparse_attn,
                    )

                total_wire = 0
                init_bytes: bytes | None = None
                n_blocks = int(max_blocks)
                for b_idx in range(n_blocks):
                    with self.live_cond:
                        if self.live_state["stop_requested"]:
                            break
                        steer_p = self.live_state["pending_prompt"]
                        trans_b = int(self.live_state.get("pending_transition_blocks", 2))
                        self.live_state["pending_prompt"] = None
                    if steer_p:
                        steers_log[str(b_idx)] = steer_p

                    with self.mlx_lock:
                        z_blk, info = streamer.step_block(prompt=steer_p, transition_blocks=trans_b)
                        _load_decoder_state(dec, live_dec_state)
                        rgb_list: list[np.ndarray] = []
                        for ci in range(z_blk.shape[2]):
                            rc = dec.decode_chunk(z_blk[0, :, ci])
                            if rc.shape[0] > 0:
                                rgb_list.append(rc)
                        live_dec_state = _save_decoder_state(dec)
                        rgb_blk = (
                            np_mod.concatenate(rgb_list, axis=0)
                            if rgb_list
                            else np_mod.empty((0, height, width, 3), dtype=np_mod.uint8)
                        )
                        if active_enh is not None and rgb_blk.shape[0] > 0:
                            rgb_blk = active_enh.enhance_frames(rgb_blk)

                    lat_blocks.append(z_blk)
                    blobs = packer.push_block(z_blk, force_klt_refresh=bool(steer_p))
                    init_just_created = False
                    if init_bytes is None and blobs:
                        init_bytes = packer.stream_init_bytes()
                        init_just_created = True
                    blk_wire = sum(len(b) for b in blobs)
                    total_wire += blk_wire
                    kbps_so_far = 8 * total_wire * 16 / (1000.0 * max(1, packer.n_rgb_frames))
                    frame_blobs, ev_mime, _ = _encode_frame_batch(rgb_blk, fmt="jpeg", quality=88)
                    ev = {
                        "type": "block",
                        "block_idx": info["block_idx"],
                        "prompt": info["prompt"],
                        "steered": bool(steer_p),
                        "steer_s": info["steer_s"],
                        "steer_alpha": info.get("steer_alpha", 1.0),
                        "steer_progress": info.get("steer_progress", ""),
                        "block_total_s": info["block_total_s"],
                        "peak_mem_gb": info["peak_mem_gb"],
                        "wire_bytes": blk_wire,
                        "total_wire_bytes": total_wire,
                        "total_rgb_frames": packer.n_rgb_frames,
                        "kbps_so_far": kbps_so_far,
                        "enhance": enh_key,
                        "mime": ev_mime,
                        "frame_bytes": frame_blobs,
                        "nmrl_chunks": list(blobs),
                    }
                    if self.moq_server is not None and self.moq_server.running:
                        if init_just_created and init_bytes is not None:
                            self.moq_server.publish_init(init_bytes)
                        block_meta = {
                            k: v
                            for k, v in ev.items()
                            if k not in ("frame_bytes", "nmrl_chunks", "mime")
                        }
                        block_meta["chunk_count"] = len(blobs)
                        block_meta["first_object_id"] = moq_chunk_seq
                        self.moq_server.publish_control(
                            MOQ_CTRL_BLOCK_META,
                            block_meta,
                            group_id=int(info["block_idx"]),
                            object_id=moq_chunk_seq,
                        )
                        for b in blobs:
                            self.moq_server.publish_chunk(
                                b,
                                group_id=int(info["block_idx"]),
                                object_id=moq_chunk_seq,
                                channels=packer.channels,
                            )
                            moq_chunk_seq += 1
                    with self.live_cond:
                        if init_bytes is not None and self.live_state.get("nmrl_init_bytes") is None:
                            self.live_state["nmrl_init_bytes"] = init_bytes
                        self.live_state["prompt"] = info["prompt"]
                        self.live_state["blocks_done"] += 1
                        self.live_state["total_wire_bytes"] = total_wire
                        self.live_state["n_rgb_frames"] = packer.n_rgb_frames
                        self._append_live_event_locked(ev)
                        self.live_cond.notify_all()
                    if self.live_block_yield_s > 0.0 and b_idx + 1 < n_blocks:
                        time.sleep(self.live_block_yield_s)

                pkt = packer.finalize_nmrl(metadata={"steers": steers_log}) if packer.chunk_blobs else b""
                if pkt:
                    out_p = self.stream_dir / out_name
                    out_p.write_bytes(pkt)
                    if lat_blocks:
                        full_lat = np_mod.concatenate(lat_blocks, axis=2)
                        np_mod.savez_compressed(out_p.with_suffix(".ref.npz"), latents=full_lat.astype(np_mod.float16))
                    lat_blocks.clear()
                    self._invalidate_clip(out_name)
                else:
                    lat_blocks.clear()
                msg = f"Saved {out_name} ({len(pkt) / 1024.0:.1f} KB, {packer.n_rgb_frames} frames)"
                done_ev = {"type": "done", "name": out_name, "bytes": len(pkt), "message": msg}
                if self.moq_server is not None and self.moq_server.running:
                    self.moq_server.publish_control(MOQ_CTRL_DONE, done_ev)
                with self.live_cond:
                    self.live_state["active"] = False
                    self.live_state["status"] = "done"
                    self.live_state["message"] = msg
                    self._append_live_event_locked(done_ev)
                    self.live_cond.notify_all()
            except Exception as exc:
                lat_blocks.clear()
                err_msg = _safe_error_message(exc, "Live generation failed")
                if self.moq_server is not None and self.moq_server.running:
                    self.moq_server.publish_control(MOQ_CTRL_ERROR, {"type": "error", "error": err_msg})
                with self.live_cond:
                    self.live_state["active"] = False
                    self.live_state["status"] = "error"
                    self.live_state["message"] = f"Live error: {err_msg}"
                    self._append_live_event_locked({"type": "error", "error": err_msg})
                    self.live_cond.notify_all()
            finally:
                lat_blocks.clear()
                live_dec_state = None
                if streamer is not None:
                    with self.mlx_lock:
                        streamer.close()

        threading.Thread(target=worker, daemon=True).start()
        return {"status": "running", "out_name": out_name}

    def steer_live(
        self,
        prompt: str | None = None,
        *,
        transition_blocks: int = 2,
        action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tb = max(1, min(4, int(transition_blocks)))
        with self.live_cond:
            if not self.live_state["active"]:
                return {"error": "Start a live stream before applying a steer"}
            if prompt is not None:
                self.live_state["pending_prompt"] = prompt
                self.live_state["pending_transition_blocks"] = tb
                self.live_state["message"] = f"Scene steer queued ({tb} blk): {prompt[:44]}"
            if action is not None:
                self.live_state["pending_action"] = dict(action)
        res: dict[str, Any] = {"status": "queued", "transition_blocks": tb}
        if prompt is not None:
            res["prompt"] = prompt
            res["message"] = f"Steer queued ({tb} blk): {prompt[:44]}"
        if action is not None:
            res["action"] = dict(action)
            res.setdefault("message", "Camera/action steer queued")
        return res

    def handle_moq_steer_datagram(self, dgram: Any) -> dict[str, Any]:
        """Dispatch an incoming WebTransport/MoQ steering datagram onto live session state."""
        from nmr_live._transport_moq import (
            MOQ_DGRAM_CAMERA_ACTION,
            MOQ_DGRAM_PING,
            MOQ_DGRAM_PROMPT_STEER,
            MOQ_DGRAM_TIER_CAP,
        )

        if dgram.msg_type == MOQ_DGRAM_PING:
            return {"pong": True}
        if dgram.msg_type == MOQ_DGRAM_PROMPT_STEER:
            prompt = str(dgram.body.get("prompt", "")).strip()
            if not prompt:
                return {"error": "Empty prompt"}
            tb = int(dgram.body.get("transition_blocks", 2))
            return self.steer_live(prompt, transition_blocks=tb)
        if dgram.msg_type == MOQ_DGRAM_CAMERA_ACTION:
            return self.steer_live(action=dict(dgram.body))
        if dgram.msg_type == MOQ_DGRAM_TIER_CAP:
            raw_tier = int(dgram.body.get("max_tier", 2))
            clamped = max(0, min(2, raw_tier))
            with self.live_cond:
                self.live_state["client_max_tier"] = clamped
            return {"status": "ok", "max_tier": clamped}
        return {"error": f"Unknown datagram type {dgram.msg_type}"}

    def live_transport_info(self) -> dict[str, Any]:
        """Return live transport capability metadata (WebTransport/MoQ + HTTP chunked fallback)."""
        info: dict[str, Any] = {
            "moq_available": False,
            "moq_url": None,
            "cert_hash_b64": None,
            "http_nmrl_url": "/api/live/stream/nmrl",
            "http_steer_url": "/api/live/steer",
            "progressive_klt": True,
        }
        if self.moq_server is not None:
            info.update(self.moq_server.transport_info())
        return info

    def stop_live(self) -> dict[str, Any]:
        with self.live_cond:
            if not self.live_state["active"]:
                return {"status": "idle", "message": "No active live stream"}
            self.live_state["stop_requested"] = True
        return {"status": "stopping", "message": "Stopping after current block and saving clip..."}

    def live_status(self) -> dict[str, Any]:
        with self.live_cond:
            return {k: v for k, v in self.live_state.items() if k not in ("events", "nmrl_init_bytes")}

    def get_benchmarks(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return measured NMR2 vs. pixel-codec benchmarks for all `.nmrl` clips in `stream_dir`."""
        bench_path = self.stream_dir / "benchmarks.json"
        with self.bench_lock:
            if refresh or not bench_path.is_file():
                _, dec = self.get_decoder(self.default_decoder)
                _, enh = self.get_enhancer("fast")
                payload = benchmark_directory(
                    self.stream_dir,
                    out_json=bench_path,
                    decoder=dec,
                    enhancer_fast=enh,
                    include_pixel_codecs=True,
                    mlx_lock=self.mlx_lock,
                )
                self.benchmarks_cache = payload
                self.benchmarks_mtime_ns = int(bench_path.stat().st_mtime_ns) if bench_path.is_file() else 0
            else:
                st = bench_path.stat()
                if self.benchmarks_cache is None or int(st.st_mtime_ns) != self.benchmarks_mtime_ns:
                    self.benchmarks_cache = json.loads(bench_path.read_text(encoding="utf-8"))
                    self.benchmarks_mtime_ns = int(st.st_mtime_ns)
                payload = self.benchmarks_cache

            # Keep response aligned with current directory contents (drop deleted clips, measure any new ones)
            current_streams = self.list_streams()
            order = [s["name"] for s in current_streams]
            title_map = {s["name"]: s["title"] for s in current_streams}
            cat_map = {s["name"]: s["category"] for s in current_streams}
            by_name = {c["name"]: dict(c) for c in payload.get("clips", []) if (self.stream_dir / c["name"]).is_file()}

            missing = [name for name in order if name not in by_name]
            if missing:
                _, dec = self.get_decoder(self.default_decoder)
                _, enh = self.get_enhancer("fast")
                for name in missing:
                    p = self.stream_dir / name
                    if p.is_file():
                        by_name[name] = benchmark_stream_vs_pixel_codecs(
                            p,
                            decoder=dec,
                            enhancer_fast=enh,
                            include_pixel_codecs=True,
                            mlx_lock=self.mlx_lock,
                        )
                updated_clips = [by_name[n] for n in order if n in by_name]
                payload = {**payload, "clips": updated_clips}
                _atomic_write_text(bench_path, json.dumps(payload, indent=2) + "\n")
                self.benchmarks_cache = payload
                self.benchmarks_mtime_ns = int(bench_path.stat().st_mtime_ns)

        ordered_clips = []
        for name in order:
            if name in by_name:
                entry = dict(by_name[name])
                entry["title"] = title_map.get(name, entry.get("title", name))
                entry["category"] = cat_map.get(name, entry.get("category", "Generated"))
                ordered_clips.append(entry)
        return {**payload, "clips": ordered_clips}
