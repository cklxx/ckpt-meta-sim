"""Fast CPU byte-pattern generators & verifiers for meta-tensor simulation."""

from __future__ import annotations

import ctypes
import hashlib
import sys
from functools import lru_cache

import numpy as np

# 64 KiB fixed entropy slab for high-speed cyclic fills in ``ring`` stress mode.
_SLAB_BYTES = 65536
_ZERO_SLAB = bytes(_SLAB_BYTES)


@lru_cache(maxsize=8)
def _repeat_slab() -> bytes:
    idx = np.arange(_SLAB_BYTES // 8, dtype=np.uint64)
    x = idx + np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x.tobytes()


@lru_cache(maxsize=4096)
def key_salt(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def _splitmix64(blocks: np.ndarray, salt: int) -> np.ndarray:
    x = blocks + np.uint64(salt)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def fill_fast_contiguous(dst_ptr: int, size: int, *, zero: bool = False) -> None:
    """Fill ``[dst_ptr, dst_ptr + size)`` at memcpy bandwidth for stress tests."""
    if size <= 0:
        return
    if zero:
        ctypes.memset(dst_ptr, 0, size)
        return
    slab = _repeat_slab()
    done = 0
    while done < size:
        n = min(_SLAB_BYTES, size - done)
        ctypes.memmove(dst_ptr + done, slab, n)
        done += n


def deterministic_bytes(
    key: str, global_offset: int, size: int, *, zero: bool = False
) -> np.ndarray:
    """Return a uint8 NumPy array of deterministic bytes for ``[global_offset, +size)``."""
    if size <= 0:
        return np.empty(0, dtype=np.uint8)
    if zero:
        return np.zeros(size, dtype=np.uint8)
    first_blk = global_offset // 8
    end_blk = (global_offset + size + 7) // 8
    blocks = np.arange(first_blk, end_blk, dtype=np.uint64)
    words = _splitmix64(blocks, key_salt(key))
    head = global_offset % 8
    return words.view(np.uint8)[head : head + size]


def fill_deterministic_contiguous(
    dst_ptr: int, key: str, global_offset: int, size: int, *, zero: bool = False
) -> None:
    if size <= 0:
        return
    if zero:
        ctypes.memset(dst_ptr, 0, size)
        return
    expected = deterministic_bytes(key, global_offset, size)
    ctypes.memmove(dst_ptr, expected.ctypes.data, size)


def verify_deterministic_contiguous(
    src_ptr: int, key: str, global_offset: int, size: int, *, zero: bool = False
) -> None:
    if size <= 0:
        return
    actual = (ctypes.c_ubyte * size).from_address(src_ptr)
    actual_arr = np.ctypeslib.as_array(actual)
    expected = deterministic_bytes(key, global_offset, size, zero=zero)
    if not np.array_equal(actual_arr, expected):
        diff = int(np.flatnonzero(actual_arr != expected)[0])
        raise ValueError(
            f"{key}: deterministic byte mismatch at global byte {global_offset + diff} "
            f"(got {int(actual_arr[diff])}, expected {int(expected[diff])})"
        )


def _tile_global_offsets(
    base: int, width: int, counts: tuple[int, ...], strides: tuple[int, ...]
) -> np.ndarray:
    offsets = np.arange(width, dtype=np.int64)
    offsets = offsets + base
    for count, stride in zip(reversed(counts), reversed(strides), strict=True):
        rows = np.arange(count, dtype=np.int64) * stride
        offsets = rows[:, None] + offsets.reshape(1, -1)
    return offsets.reshape(*counts, width)


def deterministic_strided(
    key: str,
    base: int,
    width: int,
    counts: tuple[int, ...],
    strides: tuple[int, ...],
    *,
    zero: bool = False,
) -> np.ndarray:
    if width <= 0 or any(c <= 0 for c in counts):
        return np.empty((*counts, max(width, 0)), dtype=np.uint8)
    if zero:
        return np.zeros((*counts, width), dtype=np.uint8)
    if (
        sys.byteorder == "little"
        and base % 8 == 0
        and width % 8 == 0
        and all(s % 8 == 0 for s in strides)
    ):
        word_offsets = _tile_global_offsets(
            base // 8,
            width // 8,
            counts,
            tuple(s // 8 for s in strides),
        ).astype(np.uint64)
        words = _splitmix64(word_offsets, key_salt(key))
        return np.ascontiguousarray(words).view(np.uint8).reshape(*counts, width)
    byte_offsets = _tile_global_offsets(base, width, counts, strides)
    blocks = (byte_offsets // 8).astype(np.uint64)
    words = _splitmix64(blocks, key_salt(key))
    # Extract the byte_offsets % 8 byte from each 64-bit word.
    shifts = ((byte_offsets % 8) * 8).astype(np.uint64)
    return ((words >> shifts) & np.uint64(0xFF)).astype(np.uint8)
