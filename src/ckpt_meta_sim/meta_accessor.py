"""Fast strided and ring-buffered DTensorDataAccessor for device="meta" stress simulation."""

from __future__ import annotations

import ctypes
import time
from collections.abc import Mapping
from math import prod
from typing import Any

import numpy as np
import torch
from gdtensor.access import DTensorDataAccessor, _bind_strided_to
from gdtensor.builder import Err, InvalidArgumentError, Ok
from torch.distributed.tensor import DTensor

from .patterns import (
    deterministic_bytes,
    deterministic_strided,
    fill_deterministic_contiguous,
    fill_fast_contiguous,
    verify_deterministic_contiguous,
)

_MEMCMP = ctypes.CDLL(None).memcmp
_MEMCMP.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
_MEMCMP.restype = ctypes.c_int

_DIGEST_CHUNK_BYTES = 4 << 20


def _local_tensor(tensor: Any) -> torch.Tensor:
    return (
        tensor.to_local().detach() if isinstance(tensor, DTensor) else tensor.detach()
    )


def _ownership_nbytes(ownership: Mapping[str, Any], key: str) -> int:
    nbytes_fn = getattr(ownership, "nbytes", None)
    if nbytes_fn is not None:
        return int(nbytes_fn(key))
    return sum(end - start for start, end in ownership[key])


def _scalar_bytes(tensor: torch.Tensor) -> bytes:
    host = tensor.detach().cpu().contiguous()
    return host.reshape(-1).view(torch.uint8).numpy().tobytes()


class MetaStorageAccessor(DTensorDataAccessor):
    """DTensorDataAccessor driving storage from device='meta' tensors in bounded RAM.

    Modes:
    - ``sink='ring'``: minimum-CPU stress path using cyclic slab / memset fills
      into a bounded ring buffer and zero verification overhead on load.
    - ``sink='check'``: deterministic position-indexed SplitMix64 patterns verified
      byte-for-byte inline during load (supporting elastic resharding across topologies).

    Implements both range callbacks (``read_to_buffer`` / ``write_from_buffer``)
    and GDCP's vectorized strided fast path (``_read_strided_to_buffer`` /
    ``_write_strided_from_buffer``) plus bounded ``packed_digest``.
    """

    def __init__(
        self,
        request: Any,
        *,
        pattern: str = "pos",
        sink: str = "check",
        ring_bytes: int = 16 << 20,
        scalar_expected: Mapping[str, bytes] | None = None,
        accessor_gbps: float = 0.0,
    ) -> None:
        if pattern not in ("pos", "fast", "zero"):
            raise ValueError(f"Unsupported pattern {pattern!r}; expected pos|fast|zero")
        if sink not in ("ring", "check"):
            raise ValueError(f"Unsupported sink {sink!r}; expected ring|check")
        if sink == "check" and pattern == "fast":
            # 'fast' repeats a 64 KiB slab rather than encoding global offsets; force 'pos'.
            pattern = "pos"
        if ring_bytes < 4096:
            raise ValueError("ring_bytes must be at least 4096")
        if accessor_gbps < 0:
            raise ValueError("accessor_gbps must be >= 0")

        self.request = request
        self.pattern = pattern
        self.sink = sink
        self.ring_bytes = ring_bytes
        self.scalar_expected = dict(scalar_expected or {})
        self.accessor_gbps = float(accessor_gbps)
        self.tensor_bytes: dict[str, int] = {
            key: _ownership_nbytes(request.ownership, key) for key in request.tensors
        }
        self._is_meta: dict[str, bool] = {
            key: _local_tensor(tensor).device.type == "meta"
            for key, tensor in request.tensors.items()
        }
        self._buf: bytearray | None = None
        self._buf_ptr: int = 0
        self._cursor: int = 0

        self.generated_bytes = 0
        self.loaded_bytes = 0
        self.verified_bytes = 0
        self.digest_bytes = 0
        self.range_calls = 0
        self.strided_calls = 0
        self.accessor_seconds = 0.0
        self._paced_bytes = 0
        self.loaded_by_key: dict[str, int] = dict.fromkeys(self.tensor_bytes, 0)
        self.verified_by_key: dict[str, int] = dict.fromkeys(self.tensor_bytes, 0)
        self.observed_scalars: dict[str, bytes] = {}

    def _ensure_ring(self, need: int) -> tuple[bytearray, int]:
        cap = max(min(self.ring_bytes, max(need, 4096)), 4096)
        if self._buf is None or len(self._buf) < cap:
            target = min(self.ring_bytes, max(cap, self.ring_bytes))
            self._buf = bytearray(target)
            self._cursor = 0
            arr = (ctypes.c_char * len(self._buf)).from_buffer(self._buf)
            self._buf_ptr = ctypes.addressof(arr)
            del arr
        return self._buf, self._buf_ptr

    def _next_slice(self, size: int) -> int:
        buf, ptr = self._ensure_ring(size)
        size = min(size, len(buf))
        if self._cursor + size > len(buf):
            self._cursor = 0
        offset = self._cursor
        self._cursor += size
        return ptr + offset

    def _validate_range(self, key: str, global_offset: int, size: int) -> int:
        if size < 0 or global_offset < 0:
            raise ValueError(f"{key}: negative global range ({global_offset}, {size})")
        local_offset = self.request.local_offset(key, global_offset, size)
        if local_offset < 0 or local_offset + size > self.tensor_bytes[key]:
            raise ValueError(
                f"{key}: range [{global_offset}, +{size}) outside owned bytes"
            )
        return local_offset

    @staticmethod
    def _cb(callback, ptr: int, size: int):
        res = callback(ptr, size)
        if type(res) not in (Ok, Err):
            raise ValueError(f"buffer callback must return Result, got {res!r}")
        return res

    def _handle_cpu_tensor(self, rng, callback, *, write: bool):
        key, off, size = rng.global_tensor_id, rng.global_tensor_offset, rng.size
        local_offset = self._validate_range(key, off, size)
        local = _local_tensor(self.request.tensors[key])
        if local.device.type != "cpu":
            raise ValueError(f"{key}: expected meta or cpu tensor, got {local.device}")
        host = local if local.is_contiguous() else local.contiguous()
        view = host.reshape(-1).view(torch.uint8)[local_offset : local_offset + size]
        res = self._cb(callback, view.data_ptr(), size)
        if type(res) is Err:
            return res
        if write:
            raw = view.numpy().tobytes()
            if self.sink == "check" and key in self.scalar_expected:
                exp = self.scalar_expected[key][local_offset : local_offset + size]
                if raw != exp:
                    raise ValueError(f"{key}: scalar CPU tensor mismatch")
            if host is not local:
                with torch.no_grad():
                    local.copy_(host)
            self.loaded_bytes += size
            self.loaded_by_key[key] += size
            self.verified_bytes += size
            self.verified_by_key[key] += size
        else:
            self.observed_scalars[key] = _scalar_bytes(host)
            self.generated_bytes += size
        return res

    def _finish_op(self, t0: float, op_bytes: int) -> None:
        """Record accessor duration and optionally pace to ``accessor_gbps``."""
        t1 = time.perf_counter()
        self.accessor_seconds += t1 - t0
        if self.accessor_gbps > 0.0 and op_bytes > 0:
            self._paced_bytes += op_bytes
            target_s = self._paced_bytes / (self.accessor_gbps * 1e9)
            deficit = target_s - self.accessor_seconds
            if deficit >= 0.002:
                time.sleep(deficit)
                self.accessor_seconds += time.perf_counter() - t1

    def read_to_buffer(self, global_range, read_to_buffer):
        t0 = time.perf_counter()
        self.range_calls += 1
        op_bytes = 0
        try:
            key = global_range.global_tensor_id
            if not self._is_meta[key]:
                res = self._handle_cpu_tensor(global_range, read_to_buffer, write=False)
                if type(res) is Ok:
                    op_bytes = global_range.size
                return res
            g_off, total = global_range.global_tensor_offset, global_range.size
            self._validate_range(key, g_off, total)
            if total == 0:
                return self._cb(read_to_buffer, 0, 0)
            done = 0
            zero = self.pattern == "zero"
            while done < total:
                chunk = min(total - done, self.ring_bytes)
                ptr = self._next_slice(chunk)
                if self.sink == "ring":
                    fill_fast_contiguous(ptr, chunk, zero=zero)
                else:
                    fill_deterministic_contiguous(
                        ptr, key, g_off + done, chunk, zero=zero
                    )
                res = self._cb(read_to_buffer, ptr, chunk)
                if type(res) is Err:
                    return res
                done += chunk
                op_bytes += chunk
                self.generated_bytes += chunk
            return Ok(None)
        except Exception as exc:  # noqa: BLE001
            return Err(InvalidArgumentError("global_range", str(exc)))
        finally:
            self._finish_op(t0, op_bytes)

    def write_from_buffer(self, global_range, write_from_buffer):
        t0 = time.perf_counter()
        self.range_calls += 1
        op_bytes = 0
        try:
            key = global_range.global_tensor_id
            if not self._is_meta[key]:
                res = self._handle_cpu_tensor(
                    global_range, write_from_buffer, write=True
                )
                if type(res) is Ok:
                    op_bytes = global_range.size
                return res
            g_off, total = global_range.global_tensor_offset, global_range.size
            self._validate_range(key, g_off, total)
            if total == 0:
                return self._cb(write_from_buffer, 0, 0)
            done = 0
            zero = self.pattern == "zero"
            while done < total:
                chunk = min(total - done, self.ring_bytes)
                ptr = self._next_slice(chunk)
                res = self._cb(write_from_buffer, ptr, chunk)
                if type(res) is Err:
                    return res
                op_bytes += chunk
                self.loaded_bytes += chunk
                self.loaded_by_key[key] += chunk
                if self.sink == "check":
                    verify_deterministic_contiguous(
                        ptr, key, g_off + done, chunk, zero=zero
                    )
                    self.verified_bytes += chunk
                    self.verified_by_key[key] += chunk
                done += chunk
            return Ok(None)
        except Exception as exc:  # noqa: BLE001
            return Err(InvalidArgumentError("global_range", str(exc)))
        finally:
            self._finish_op(t0, op_bytes)

    def _validate_strided_tile(
        self,
        key: str,
        base: int,
        width: int,
        counts: tuple[int, ...],
        strides: tuple[int, ...],
    ) -> bool:
        if width < 0 or any(
            c < 0 or s < 0 for c, s in zip(counts, strides, strict=True)
        ):
            return False
        total_rows = prod(counts)
        if width == 0 or total_rows == 0:
            return True
        if base < 0:
            return False
        local_offset = self.request.local_offset
        if len(counts) == 1:
            stride = strides[0]
            try:
                first_local = local_offset(key, base, width)
                last_off = base + (counts[0] - 1) * stride
                last_local = local_offset(key, last_off, width)
            except ValueError:
                return False
            expected_last = first_local + (counts[0] - 1) * width
            # Fast affine-contiguous-packed check: all rows fall consecutively in one interval.
            if (
                last_local == expected_last
                and 0 <= first_local
                and expected_last + width <= self.tensor_bytes[key]
            ):
                return True
        # Exact validation for multi-dim or split intervals; decline cleanly if invalid.
        cur_counts = counts
        cur_strides = strides
        offsets = [base]
        for c, s in zip(cur_counts, cur_strides, strict=True):
            offsets = [o + i * s for o in offsets for i in range(c)]
        for off in offsets:
            try:
                lo = local_offset(key, off, width)
            except ValueError:
                return False
            if lo < 0 or lo + width > self.tensor_bytes[key]:
                return False
        return True

    def _strided_cpu(
        self,
        key: str,
        base: int,
        width: int,
        counts: tuple[int, ...],
        strides: tuple[int, ...],
        mv: memoryview,
        *,
        write: bool,
    ):
        t0 = time.perf_counter()
        self.strided_calls += 1
        op_bytes = 0
        try:
            local = _local_tensor(self.request.tensors[key])
            if local.device.type != "cpu":
                return NotImplemented
            host = local if local.is_contiguous() else local.contiguous()
            host_u8 = host.reshape(-1).view(torch.uint8).numpy()
            dst = np.frombuffer(mv, dtype=np.uint8)
            offsets = [base]
            for c, s in zip(counts, strides, strict=True):
                offsets = [o + i * s for o in offsets for i in range(c)]
            pos = 0
            local_offset = self.request.local_offset
            for off in offsets:
                lo = local_offset(key, off, width)
                if write:
                    host_u8[lo : lo + width] = dst[pos : pos + width]
                else:
                    dst[pos : pos + width] = host_u8[lo : lo + width]
                pos += width
            total = len(dst)
            op_bytes = total
            if write:
                if (
                    self.sink == "check"
                    and key in self.scalar_expected
                    and total == len(host_u8)
                    and host_u8.tobytes() != self.scalar_expected[key]
                ):
                    raise ValueError(f"{key}: scalar CPU tensor mismatch")
                if host is not local:
                    with torch.no_grad():
                        local.copy_(host)
                self.loaded_bytes += total
                self.loaded_by_key[key] += total
                self.verified_bytes += total
                self.verified_by_key[key] += total
            else:
                self.observed_scalars[key] = _scalar_bytes(host)
                self.generated_bytes += total
            return Ok(None)
        except Exception as exc:  # noqa: BLE001
            return Err(InvalidArgumentError("global_range", str(exc)))
        finally:
            self._finish_op(t0, op_bytes)

    @_bind_strided_to(read_to_buffer)
    def _read_strided_to_buffer(self, key, base, width, counts, strides, buffer):
        if key not in self._is_meta:
            return NotImplemented
        counts = tuple(counts)
        strides = tuple(strides)
        mv = memoryview(buffer).cast("B")
        expected_len = width * prod(counts)
        if len(mv) != expected_len:
            return Err(
                InvalidArgumentError(
                    "buffer",
                    f"{key}: buffer has {len(mv)} bytes, expected {expected_len}",
                )
            )
        if not self._validate_strided_tile(key, base, width, counts, strides):
            return NotImplemented
        if not self._is_meta[key]:
            return self._strided_cpu(key, base, width, counts, strides, mv, write=False)
        t0 = time.perf_counter()
        self.strided_calls += 1
        op_bytes = 0
        try:
            if expected_len == 0:
                return Ok(None)
            zero = self.pattern == "zero"
            if self.sink == "ring":
                arr = np.frombuffer(mv, dtype=np.uint8)
                if zero:
                    arr.fill(0)
                else:
                    ptr = arr.ctypes.data
                    fill_fast_contiguous(ptr, expected_len, zero=False)
            else:
                expected = deterministic_strided(
                    key, base, width, counts, strides, zero=zero
                )
                dst = np.frombuffer(mv, dtype=np.uint8).reshape(*counts, width)
                np.copyto(dst, expected)
            op_bytes = expected_len
            self.generated_bytes += expected_len
            return Ok(None)
        finally:
            self._finish_op(t0, op_bytes)

    @_bind_strided_to(write_from_buffer)
    def _write_strided_from_buffer(self, key, base, width, counts, strides, buffer):
        if key not in self._is_meta:
            return NotImplemented
        counts = tuple(counts)
        strides = tuple(strides)
        mv = memoryview(buffer).cast("B")
        expected_len = width * prod(counts)
        if len(mv) != expected_len:
            return Err(
                InvalidArgumentError(
                    "buffer",
                    f"{key}: buffer has {len(mv)} bytes, expected {expected_len}",
                )
            )
        if not self._validate_strided_tile(key, base, width, counts, strides):
            return NotImplemented
        if not self._is_meta[key]:
            return self._strided_cpu(key, base, width, counts, strides, mv, write=True)
        t0 = time.perf_counter()
        self.strided_calls += 1
        op_bytes = 0
        try:
            if expected_len == 0:
                return Ok(None)
            op_bytes = expected_len
            self.loaded_bytes += expected_len
            self.loaded_by_key[key] += expected_len
            if self.sink == "check":
                actual = np.frombuffer(mv, dtype=np.uint8).reshape(*counts, width)
                expected = deterministic_strided(
                    key, base, width, counts, strides, zero=(self.pattern == "zero")
                )
                if not np.array_equal(actual, expected):
                    diff_idx = int(
                        np.flatnonzero(actual.reshape(-1) != expected.reshape(-1))[0]
                    )
                    return Err(
                        InvalidArgumentError(
                            "global_range",
                            f"{key}: strided byte mismatch at flat index {diff_idx}",
                        )
                    )
                self.verified_bytes += expected_len
                self.verified_by_key[key] += expected_len
            return Ok(None)
        finally:
            self._finish_op(t0, op_bytes)

    def packed_digest(self, key: str, digest: Any, nbytes: int) -> bool:
        """Bounded-memory replica hashing matching the generated byte stream."""
        if key not in self._is_meta:
            return False
        if not self._is_meta[key]:
            local = _local_tensor(self.request.tensors[key])
            if local.device.type != "cpu":
                return False
            raw = local.contiguous().reshape(-1).view(torch.uint8).numpy()
            if len(raw) != nbytes:
                return False
            digest.update(memoryview(raw))
            self.digest_bytes += nbytes
            return True
        t0 = time.perf_counter()
        try:
            runs = self.request.ownership[key]
            zero = self.pattern == "zero"
            chunk_cap = min(_DIGEST_CHUNK_BYTES, self.ring_bytes)
            slab = bytes(chunk_cap) if zero else None
            buf = None
            ptr = 0
            if not zero and self.sink == "ring":
                buf = bytearray(chunk_cap)
                ptr = ctypes.addressof((ctypes.c_char * chunk_cap).from_buffer(buf))
                fill_fast_contiguous(ptr, chunk_cap, zero=False)
            hashed = 0
            for start, end in runs:
                cursor = start
                while cursor < end:
                    n = min(chunk_cap, end - cursor)
                    if zero and slab is not None:
                        digest.update(memoryview(slab)[:n])
                    elif self.sink == "ring" and buf is not None:
                        # Repeat consistent pattern per run in ring mode for deterministic replica checks.
                        digest.update(memoryview(buf)[:n])
                    else:
                        digest.update(deterministic_bytes(key, cursor, n, zero=zero))
                    cursor += n
                    hashed += n
            self.digest_bytes += hashed
            return hashed == nbytes
        finally:
            self.accessor_seconds += time.perf_counter() - t0

    def verify_coverage(self) -> None:
        if self.sink != "check":
            return
        for key, expected in self.tensor_bytes.items():
            loaded = self.loaded_by_key[key]
            verified = self.verified_by_key[key]
            if (loaded, verified) != (expected, expected):
                raise ValueError(
                    f"{key}: coverage check failed (expected={expected}, "
                    f"loaded={loaded}, verified={verified})"
                )

    def finish(self) -> None:
        pass

    def close(self) -> None:
        self._buf = None
        self._buf_ptr = 0
        self._cursor = 0
