"""Checkpoint execution engines (GDCP Megatron, GDCP FSDP2, Native DCP) on CPU/Meta."""

from __future__ import annotations

import math
import time
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint._sharded_tensor_utils import _flatten_sharded_tensors
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex
from torch.distributed.checkpoint.planner import LoadItemType, WriteItemType
from torch.distributed.tensor import DTensor

from .meta_accessor import MetaStorageAccessor, _local_tensor, _scalar_bytes
from .patterns import deterministic_bytes, fill_fast_contiguous
from .telemetry import ExclusiveTimer, peak_rss_bytes, size_histogram

_NATIVE_TILE_BYTES = 4 << 20
_WINDOW_PAUSE_BYTES = 256 << 20


def _pause_wrapper(accessor, pause_seconds: float, state: dict[str, float]):
    if pause_seconds <= 0:
        return accessor
    # Simulate periodic compute/network exchange pauses (e.g., per 256 MiB window).
    state.setdefault("window_acc", 0.0)
    state.setdefault("pause_s", 0.0)

    def _maybe_pause(nbytes: int) -> None:
        state["window_acc"] += nbytes
        while state["window_acc"] >= _WINDOW_PAUSE_BYTES:
            state["window_acc"] -= _WINDOW_PAUSE_BYTES
            time.sleep(pause_seconds)
            state["pause_s"] += pause_seconds

    orig_r = accessor.read_to_buffer
    orig_w = accessor.write_from_buffer
    orig_rs = getattr(accessor, "_read_strided_to_buffer", None)
    orig_ws = getattr(accessor, "_write_strided_from_buffer", None)

    def wrap_r(rng, cb):
        _maybe_pause(rng.size)
        return orig_r(rng, cb)

    def wrap_w(rng, cb):
        _maybe_pause(rng.size)
        return orig_w(rng, cb)

    accessor.read_to_buffer = wrap_r
    accessor.write_from_buffer = wrap_w
    if orig_rs is not None:

        def wrap_rs(key, base, width, counts, strides, buffer):
            _maybe_pause(width * math.prod(counts))
            return orig_rs(key, base, width, counts, strides, buffer)

        wrap_rs._range_callback = wrap_r
        accessor._read_strided_to_buffer = wrap_rs
    if orig_ws is not None:

        def wrap_ws(key, base, width, counts, strides, buffer):
            _maybe_pause(width * math.prod(counts))
            return orig_ws(key, base, width, counts, strides, buffer)

        wrap_ws._range_callback = wrap_w
        accessor._write_strided_from_buffer = wrap_ws
    return accessor


def _fileio_stats(tracer) -> dict[str, Any]:
    counters = dict(tracer.counters)
    op_counts = dict(tracer.op_counts)
    records = tracer.records
    out: dict[str, Any] = {
        "pread_ops": int(op_counts.get("pread", 0)),
        "pwrite_ops": int(op_counts.get("pwrite", 0)),
        "pread_bytes": int(counters.get("pread_bytes", 0)),
        "pwrite_bytes": int(counters.get("pwrite_bytes", 0)),
    }
    if records:
        w = [r for r in records if r.op == "pwrite"]
        r = [r for r in records if r.op == "pread"]
        if w:
            out["pwrite_size_hist"] = size_histogram(w)
        if r:
            out["pread_size_hist"] = size_histogram(r)
    return out


class _GdcpBaseEngine:
    """Shared instrumentation and MetaStorageAccessor wiring for GDCP engines."""

    def _run_gdcp(
        self,
        *,
        mode: str,
        path: Path,
        ckpt_state: dict[str, Any],
        call_fn,
        fmt: str,
        device: str,
        sink: str,
        pattern: str,
        ring_bytes: int,
        trace_io: bool,
        allow_divergent_replicas: bool,
        compute_pause_ms: float,
        instrument: bool = True,
        accessor_gbps: float = 0.0,
        global_steps: int | None = None,
        expected_scalar_step: float = 7.0,
    ) -> dict[str, Any]:
        import gdcp.adapters._megatron_optimizer as g_mopt
        import gdcp.adapters.dcp as g_dcp
        import gdcp.adapters.torch_access as g_tacc
        import gdcp.core as g_core
        import gdcp.desc as g_desc
        import gdtensor_conn.access as gc_acc
        import gdtensor_conn.iobackend as gc_io

        timer = ExclusiveTimer()
        active: list[MetaStorageAccessor] = []
        pause_state = {"window_acc": 0.0, "pause_s": 0.0}
        tracers: list[gc_io.IoTracer] = []
        acc_counts = {"strided_calls": 0, "range_calls": 0}

        def timed_fn(fn, bucket: str, count_key: str | None = None):
            def wrapped(*args, **kwargs):
                if count_key is not None:
                    acc_counts[count_key] += 1
                with timer.track(bucket):
                    return fn(*args, **kwargs)

            return wrapped

        def wrap_storage_strided(
            orig, bucket: str, range_wrapper, count_key: str | None = None
        ):
            def wrapped(*args, **kwargs):
                if count_key is not None:
                    acc_counts[count_key] += 1
                with timer.track(bucket):
                    return orig(*args, **kwargs)

            wrapped._range_callback = range_wrapper
            return wrapped

        def factory(request):
            scalars = {
                k: _scalar_bytes(torch.full_like(_local_tensor(v), float(expected_scalar_step)))
                for k, v in request.tensors.items()
                if _local_tensor(v).device.type != "meta"
                and _local_tensor(v).ndim == 0
                and k.endswith(".step")
            }
            acc = MetaStorageAccessor(
                request,
                pattern=pattern,
                sink=sink,
                ring_bytes=ring_bytes,
                scalar_expected=scalars,
                accessor_gbps=accessor_gbps,
            )
            active.append(acc)
            wrapped = _pause_wrapper(acc, compute_pause_ms / 1000.0, pause_state)
            if instrument:
                # Track meta accessor spans in ExclusiveTimer so enclosing cpu_plan_s excludes them.
                r_wrap = timed_fn(wrapped.read_to_buffer, "accessor_s")
                w_wrap = timed_fn(wrapped.write_from_buffer, "accessor_s")
                wrapped.read_to_buffer = r_wrap
                wrapped.write_from_buffer = w_wrap
                if hasattr(wrapped, "_read_strided_to_buffer"):
                    wrapped._read_strided_to_buffer = wrap_storage_strided(
                        wrapped._read_strided_to_buffer, "accessor_s", r_wrap
                    )
                if hasattr(wrapped, "_write_strided_from_buffer"):
                    wrapped._write_strided_from_buffer = wrap_storage_strided(
                        wrapped._write_strided_from_buffer, "accessor_s", w_wrap
                    )
            return wrapped

        # Hook IoTracer constructor so every FileIO session shares our trace setting without
        # mutating FileIO.pread / FileIO.pwrite (which would disable os.preadv & coalescing!).
        orig_fileio_init = gc_io.FileIO.__init__

        def tracked_fileio_init(self_io, tracer=None):
            if tracer is None:
                tracer = gc_io.IoTracer(record_events=trace_io)
            elif trace_io and not tracer.record_events:
                tracer.record_events = True
            tracers.append(tracer)
            orig_fileio_init(self_io, tracer)

        def patch_accessor(
            stack: ExitStack, owner: Any, bucket: str, *, count_calls: bool
        ) -> None:
            r_wrap = timed_fn(
                owner.read_to_buffer,
                bucket,
                "range_calls" if count_calls else None,
            )
            w_wrap = timed_fn(
                owner.write_from_buffer,
                bucket,
                "range_calls" if count_calls else None,
            )
            stack.enter_context(patch.object(owner, "read_to_buffer", r_wrap))
            stack.enter_context(patch.object(owner, "write_from_buffer", w_wrap))
            if hasattr(owner, "_read_strided_to_buffer"):
                stack.enter_context(
                    patch.object(
                        owner,
                        "_read_strided_to_buffer",
                        wrap_storage_strided(
                            owner._read_strided_to_buffer,
                            bucket,
                            r_wrap,
                            "strided_calls" if count_calls else None,
                        ),
                    )
                )
            if hasattr(owner, "_write_strided_from_buffer"):
                stack.enter_context(
                    patch.object(
                        owner,
                        "_write_strided_from_buffer",
                        wrap_storage_strided(
                            owner._write_strided_from_buffer,
                            bucket,
                            w_wrap,
                            "strided_calls" if count_calls else None,
                        ),
                    )
                )

        hooks = [
            (g_core, "_prepare_save", "cpu_plan_s"),
            (g_core, "_prepare_load", "cpu_plan_s"),
            (g_core, "_prepare_load_view", "cpu_plan_s"),
            (g_core, "_agree", "collective_s"),
            (g_core, "_collective", "collective_s"),
            (g_core, "rank_save", "cpu_plan_s"),
            (g_core, "rank_load", "cpu_plan_s"),
            (g_desc, "read_manifest", "metadata_io_s"),
            (g_desc, "write_manifest", "metadata_io_s"),
            (g_dcp, "_read_metadata_bytes", "metadata_io_s")
            if hasattr(g_dcp, "_read_metadata_bytes")
            else (g_dcp, "read_metadata", "metadata_io_s"),
            (gc_io.FileIO, "create_staging", "metadata_io_s"),
            (gc_io.FileIO, "sync", "commit_s"),
            (gc_io.FileIO, "publish", "commit_s"),
            (g_dcp._SaveSession, "commit", "commit_s"),
        ]

        try:
            with ExitStack() as stack:
                if instrument:
                    stack.enter_context(
                        patch.object(gc_io.FileIO, "__init__", tracked_fileio_init)
                    )
                    stack.enter_context(
                        patch.object(
                            gc_io,
                            "_write_fd_tile",
                            timed_fn(gc_io._write_fd_tile, "payload_io_s"),
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            gc_io,
                            "_read_fd_tile",
                            timed_fn(gc_io._read_fd_tile, "payload_io_s"),
                        )
                    )
                    # Preserve _range_callback identity when timing accessors!
                    patch_accessor(
                        stack,
                        gc_acc.StorageDataAccessor,
                        "payload_io_s",
                        count_calls=False,
                    )
                    if device != "meta":
                        patch_accessor(
                            stack,
                            g_tacc.TorchAccessor,
                            "accessor_s",
                            count_calls=True,
                        )
                        stack.enter_context(
                            patch.object(
                                g_tacc.TorchAccessor,
                                "finish",
                                timed_fn(g_tacc.TorchAccessor.finish, "accessor_s"),
                            )
                        )
                        patch_accessor(
                            stack,
                            g_mopt.StreamingMegatronOptimizerAccessor,
                            "accessor_s",
                            count_calls=True,
                        )
                        for m_attr in ("_gdcp_drain", "finish"):
                            if hasattr(
                                g_mopt.StreamingMegatronOptimizerAccessor, m_attr
                            ):
                                stack.enter_context(
                                    patch.object(
                                        g_mopt.StreamingMegatronOptimizerAccessor,
                                        m_attr,
                                        timed_fn(
                                            getattr(
                                                g_mopt.StreamingMegatronOptimizerAccessor,
                                                m_attr,
                                            ),
                                            "accessor_s",
                                        ),
                                    )
                                )
                    for owner, attr, bucket in hooks:
                        if hasattr(owner, attr):
                            stack.enter_context(
                                patch.object(
                                    owner, attr, timed_fn(getattr(owner, attr), bucket)
                                )
                            )

                kwargs: dict[str, Any] = {}
                if device == "meta":
                    kwargs["data_accessor"] = factory
                if mode == "save":
                    kwargs["checkpoint_format"] = fmt
                    if allow_divergent_replicas:
                        kwargs["allow_divergent_model_replicas"] = True
                    if global_steps is not None:
                        kwargs["global_steps"] = int(global_steps)

                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                call_fn(str(path), ckpt_state, **kwargs)
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_s = time.perf_counter() - t0

            if device == "meta" and mode == "load" and sink == "check":
                for acc in active:
                    acc.verify_coverage()

            merged_io = {
                "pread_ops": 0,
                "pwrite_ops": 0,
                "pread_bytes": 0,
                "pwrite_bytes": 0,
            }
            w_recs, r_recs = [], []
            for tr in tracers:
                st = _fileio_stats(tr)
                for k in merged_io:
                    merged_io[k] += st[k]
                if tr.records:
                    w_recs.extend(x for x in tr.records if x.op == "pwrite")
                    r_recs.extend(x for x in tr.records if x.op == "pread")
            if w_recs:
                merged_io["pwrite_size_hist"] = size_histogram(w_recs)
            if r_recs:
                merged_io["pread_size_hist"] = size_histogram(r_recs)

            stages = dict(timer.totals)
            accessor_s = sum(a.accessor_seconds for a in active)
            if accessor_s > 0 and "accessor_s" not in stages:
                stages["accessor_s"] = accessor_s
            if pause_state["pause_s"] > 0:
                stages["simulated_pause_s"] = pause_state["pause_s"]

            moved_bytes = sum(
                a.generated_bytes if mode == "save" else a.loaded_bytes for a in active
            )
            verified_bytes = sum(a.verified_bytes for a in active)
            strided_calls = (
                sum(a.strided_calls for a in active)
                if device == "meta"
                else acc_counts["strided_calls"]
            )
            range_calls = (
                sum(a.range_calls for a in active)
                if device == "meta"
                else acc_counts["range_calls"]
            )
            if device != "meta":
                moved_bytes = int(
                    merged_io["pwrite_bytes"]
                    if mode == "save"
                    else merged_io["pread_bytes"]
                )

            return {
                "wall_s": wall_s,
                "bytes": moved_bytes,
                "verified_bytes": verified_bytes,
                "digest_bytes": sum(a.digest_bytes for a in active),
                "strided_calls": strided_calls,
                "range_calls": range_calls,
                "byte_verified": bool(
                    device == "meta" and mode == "load" and sink == "check"
                ),
                "peak_rss_bytes": peak_rss_bytes(),
                "stages": stages,
                "io": merged_io,
            }
        finally:
            for acc in active:
                acc.close()


class GdcpMegatronEngine(_GdcpBaseEngine):
    def transfer(
        self,
        *,
        mode: str,
        path: Path,
        state: dict[str, Any],
        fmt: str,
        device: str,
        sink: str,
        pattern: str,
        ring_bytes: int,
        trace_io: bool,
        allow_divergent_replicas: bool,
        compute_pause_ms: float,
        unpadded_vocab_size: int | None = None,
        instrument: bool = True,
        accessor_gbps: float = 0.0,
        global_steps: int | None = None,
        expected_scalar_step: float = 7.0,
    ) -> dict[str, Any]:
        from gdcp import MegatronCheckpointer

        fn = getattr(MegatronCheckpointer, mode)
        if unpadded_vocab_size is not None:
            call_fn = partial(fn, unpadded_vocab_size=unpadded_vocab_size)
        else:
            call_fn = fn
        return self._run_gdcp(
            mode=mode,
            path=path,
            ckpt_state=state,
            call_fn=call_fn,
            fmt=fmt,
            device=device,
            sink=sink,
            pattern=pattern,
            ring_bytes=ring_bytes,
            trace_io=trace_io,
            allow_divergent_replicas=allow_divergent_replicas,
            compute_pause_ms=compute_pause_ms,
            instrument=instrument,
            accessor_gbps=accessor_gbps,
            global_steps=global_steps,
            expected_scalar_step=expected_scalar_step,
        )


class GdcpFSDP2Engine(_GdcpBaseEngine):
    def transfer(
        self,
        *,
        mode: str,
        path: Path,
        state: dict[str, Any],
        fmt: str,
        device: str,
        sink: str,
        pattern: str,
        ring_bytes: int,
        trace_io: bool,
        allow_divergent_replicas: bool,
        compute_pause_ms: float,
        instrument: bool = True,
        accessor_gbps: float = 0.0,
        global_steps: int | None = None,
        expected_scalar_step: float = 7.0,
    ) -> dict[str, Any]:
        from gdcp import FSDP2Checkpointer

        fn = getattr(FSDP2Checkpointer, mode)
        return self._run_gdcp(
            mode=mode,
            path=path,
            ckpt_state=state,
            call_fn=fn,
            fmt=fmt,
            device=device,
            sink=sink,
            pattern=pattern,
            ring_bytes=ring_bytes,
            trace_io=trace_io,
            allow_divergent_replicas=allow_divergent_replicas,
            compute_pause_ms=compute_pause_ms,
            instrument=instrument,
            accessor_gbps=accessor_gbps,
            global_steps=global_steps,
            expected_scalar_step=expected_scalar_step,
        )


def _c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return tuple(out)


def _tiles(offsets: tuple[int, ...], sizes: tuple[int, ...], max_elems: int):
    if not sizes or math.prod(sizes) <= max_elems:
        yield ChunkStorageMetadata(offsets=torch.Size(offsets), sizes=torch.Size(sizes))
        return
    inner = math.prod(sizes[1:])
    if inner <= max_elems:
        rows = max(1, max_elems // inner)
        for delta in range(0, sizes[0], rows):
            count = min(rows, sizes[0] - delta)
            yield ChunkStorageMetadata(
                offsets=torch.Size((offsets[0] + delta, *offsets[1:])),
                sizes=torch.Size((count, *sizes[1:])),
            )
        return
    for d in range(sizes[0]):
        for tail in _tiles(offsets[1:], sizes[1:], max_elems):
            yield ChunkStorageMetadata(
                offsets=torch.Size((offsets[0] + d, *tail.offsets)),
                sizes=torch.Size((1, *tail.sizes)),
            )


def _dense_slice_from_pattern(
    key: str,
    global_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    sizes: tuple[int, ...],
    dtype: torch.dtype,
    *,
    pattern: str,
    sink: str,
) -> torch.Tensor:
    if pattern == "zero":
        return torch.zeros(sizes, dtype=dtype)
    elem_sz = torch.empty((), dtype=dtype).element_size()
    if sink == "ring":
        nbytes = math.prod(sizes) * elem_sz
        buf = torch.empty(sizes, dtype=dtype)
        fill_fast_contiguous(buf.data_ptr(), nbytes, zero=False)
        return buf
    # Compute global byte ranges per innermost slice so non-zero dim splits match across layouts!
    strides = _c_strides(global_shape)
    row_elems = sizes[-1] if sizes else 1
    row_bytes = row_elems * elem_sz
    out = torch.empty(sizes, dtype=dtype)
    out_u8 = out.reshape(-1).view(torch.uint8).numpy()
    outer = sizes[:-1]
    if not outer:
        elem_off = sum(o * s for o, s in zip(offsets, strides, strict=True))
        arr = deterministic_bytes(key, elem_off * elem_sz, row_bytes, zero=False)
        out_u8[:] = arr
        return out
    cursor = 0
    for idx in np.ndindex(*outer):
        coords = tuple(offsets[d] + idx[d] for d in range(len(outer))) + (offsets[-1],)
        elem_off = sum(c * s for c, s in zip(coords, strides, strict=True))
        out_u8[cursor : cursor + row_bytes] = deterministic_bytes(
            key, elem_off * elem_sz, row_bytes, zero=False
        )
        cursor += row_bytes
    return out


class _MetaSavePlanner(dcp.DefaultSavePlanner):
    def __init__(self, *, pattern: str, sink: str, compute_pause_ms: float) -> None:
        super().__init__()
        self.pattern = pattern
        self.sink = sink
        self.compute_pause_ms = compute_pause_ms
        self.bytes_moved = 0
        self.accessor_s = 0.0
        self.window_acc = 0
        self.pause_s = 0.0

    def create_local_plan(self):
        plan = super().create_local_plan()
        items = []
        for item in plan.items:
            if item.type == WriteItemType.BYTE_IO:
                items.append(item)
                continue
            data = item.tensor_data
            elem_sz = torch.empty((), dtype=data.properties.dtype).element_size()
            cap = max(1, _NATIVE_TILE_BYTES // elem_sz)
            for chunk in _tiles(
                tuple(data.chunk.offsets), tuple(data.chunk.sizes), cap
            ):
                items.append(
                    replace(
                        item,
                        index=MetadataIndex(item.index.fqn, chunk.offsets),
                        type=WriteItemType.SHARD,
                        tensor_data=replace(data, chunk=chunk),
                    )
                )
        return replace(plan, items=items)

    def resolve_data(self, item):
        t0 = time.perf_counter()
        if item.type == WriteItemType.BYTE_IO or item.tensor_data is None:
            out = super().resolve_data(item)
            self.accessor_s += time.perf_counter() - t0
            return out
        data = item.tensor_data
        key = item.index.fqn
        source = self.state_dict[key]
        if not isinstance(source, torch.Tensor):
            out = super().resolve_data(item)
            self.accessor_s += time.perf_counter() - t0
            return out
        local = _local_tensor(source)
        offsets = tuple(data.chunk.offsets)
        sizes = tuple(data.chunk.sizes)
        if local.is_meta:
            out = _dense_slice_from_pattern(
                key,
                tuple(data.size),
                offsets,
                sizes,
                source.dtype,
                pattern=self.pattern,
                sink=self.sink,
            )
        else:
            if isinstance(source, DTensor):
                origin = source.__create_chunk_list__()[0].offsets
                rel = tuple(a - b for a, b in zip(offsets, origin, strict=True))
            else:
                rel = offsets
            view = local
            for ax, (st, ln) in enumerate(zip(rel, sizes, strict=True)):
                view = view.narrow(ax, st, ln)
            out = view.contiguous().cpu()
        self.bytes_moved += out.nbytes
        self.accessor_s += time.perf_counter() - t0
        if self.compute_pause_ms > 0:
            self.window_acc += out.nbytes
            while self.window_acc >= _WINDOW_PAUSE_BYTES:
                self.window_acc -= _WINDOW_PAUSE_BYTES
                time.sleep(self.compute_pause_ms / 1000.0)
                self.pause_s += self.compute_pause_ms / 1000.0
        return out


class _MetaLoadPlanner(dcp.DefaultLoadPlanner):
    def __init__(self, *, pattern: str, sink: str, ring_bytes: int) -> None:
        super().__init__()
        self.pattern = pattern
        self.sink = sink
        self.ring_bytes = ring_bytes
        self.ring = torch.empty(min(_NATIVE_TILE_BYTES, ring_bytes), dtype=torch.uint8)
        self.bytes_moved = 0
        self.verified_bytes = 0
        self.accessor_s = 0.0

    def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
        # Mirror DefaultLoadPlanner.set_up_planner without _init_state_dict(),
        # keeping device="meta" tensors unallocated across save/load/reshard.
        self.original_state_dict = state_dict
        if self.flatten_sharded_tensors:
            state_dict = _flatten_sharded_tensors(state_dict)
        if self.flatten_state_dict:
            state_dict, self.mappings = flatten_state_dict(state_dict)
        self.state_dict = state_dict
        self.metadata = metadata
        self.is_coordinator = is_coordinator

    def create_local_plan(self):
        plan = super().create_local_plan()
        items = []
        cap_bytes = self.ring.numel()
        for req in plan.items:
            if (
                req.type == LoadItemType.BYTE_IO
                or req.dest_index.fqn not in self.state_dict
            ):
                items.append(req)
                continue
            target = self.lookup_tensor(req.dest_index)
            if not isinstance(target, torch.Tensor):
                items.append(req)
                continue
            elem_sz = target.element_size()
            cap = max(1, cap_bytes // elem_sz)
            if math.prod(req.lengths) <= cap:
                items.append(req)
                continue
            for tile in _tiles(tuple(req.dest_offsets), tuple(req.lengths), cap):
                s_offs = torch.Size(
                    s + t - d
                    for s, t, d in zip(
                        req.storage_offsets, tile.offsets, req.dest_offsets, strict=True
                    )
                )
                items.append(
                    replace(
                        req,
                        dest_offsets=tile.offsets,
                        storage_offsets=s_offs,
                        lengths=tile.sizes,
                    )
                )
        return replace(plan, items=items)

    def resolve_tensor(self, req):
        target = self.lookup_tensor(req.dest_index)
        local = _local_tensor(target)
        if not local.is_meta:
            view = local
            for ax, (st, ln) in enumerate(
                zip(req.dest_offsets, req.lengths, strict=True)
            ):
                view = view.narrow(ax, st, ln)
            return view
        n = math.prod(req.lengths)
        return self.ring.view(target.dtype)[:n].view(req.lengths)

    def commit_tensor(self, req, tensor):
        t0 = time.perf_counter()
        key = req.dest_index.fqn
        self.bytes_moved += tensor.nbytes
        if self.sink != "check":
            self.accessor_s += time.perf_counter() - t0
            return
        dest = self.lookup_tensor(req.dest_index)
        local = _local_tensor(dest)
        if local.is_meta:
            meta_entry = (
                self.metadata.state_dict_metadata.get(key)
                if self.metadata is not None
                else None
            )
            global_shape = (
                tuple(meta_entry.size)
                if meta_entry is not None and hasattr(meta_entry, "size")
                else tuple(dest.shape)
            )
            global_offs = tuple(
                a + b for a, b in zip(req.dest_index.offset, req.dest_offsets)
            )
            expected = _dense_slice_from_pattern(
                key,
                global_shape,
                global_offs,
                tuple(req.lengths),
                tensor.dtype,
                pattern=self.pattern,
                sink="check",
            )
            if not torch.equal(
                tensor.reshape(-1).view(torch.uint8),
                expected.reshape(-1).view(torch.uint8),
            ):
                raise ValueError(
                    f"{key}: native DCP meta byte mismatch at {global_offs}"
                )
            self.verified_bytes += tensor.nbytes
        self.accessor_s += time.perf_counter() - t0


class NativeDcpEngine:
    """Bounded-memory PyTorch native DCP engine for FSDP2 & Megatron DTensor state dicts."""

    def transfer(
        self,
        *,
        mode: str,
        path: Path,
        state: dict[str, Any],
        device: str,
        sink: str,
        pattern: str,
        ring_bytes: int,
        fsync: bool = False,
        thread_count: int = 1,
        compute_pause_ms: float = 0.0,
        instrument: bool = True,
        accessor_gbps: float = 0.0,
        global_steps: int | None = None,
    ) -> dict[str, Any]:
        del instrument, accessor_gbps, global_steps
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if mode == "save":
            writer = FileSystemWriter(
                str(path),
                single_file_per_rank=True,
                sync_files=fsync,
                thread_count=thread_count,
            )
            planner = _MetaSavePlanner(
                pattern=pattern, sink=sink, compute_pause_ms=compute_pause_ms
            )
            dcp.save(state_dict=state, storage_writer=writer, planner=planner)
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            stages: dict[str, float] = {"accessor_s": planner.accessor_s}
            if planner.pause_s > 0:
                stages["simulated_pause_s"] = planner.pause_s
            return {
                "wall_s": wall_s,
                "bytes": planner.bytes_moved,
                "verified_bytes": 0,
                "digest_bytes": 0,
                "strided_calls": 0,
                "range_calls": 0,
                "byte_verified": False,
                "peak_rss_bytes": peak_rss_bytes(),
                "stages": stages,
                "io": {},
            }

        reader = FileSystemReader(str(path))
        planner = _MetaLoadPlanner(pattern=pattern, sink=sink, ring_bytes=ring_bytes)
        dcp.load(state_dict=state, storage_reader=reader, planner=planner)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        return {
            "wall_s": wall_s,
            "bytes": planner.bytes_moved,
            "verified_bytes": planner.verified_bytes,
            "digest_bytes": 0,
            "strided_calls": 0,
            "range_calls": 0,
            "byte_verified": (sink == "check"),
            "peak_rss_bytes": peak_rss_bytes(),
            "stages": {"accessor_s": planner.accessor_s},
            "io": {},
        }
