"""Unified distributed KV storage adapters (EIC, SGLang HiCache, Mooncake, POSIX) and Query Cache."""

from __future__ import annotations

import hashlib
import json
import multiprocessing.shared_memory as shm
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from ctypes import c_char
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .patterns import deterministic_bytes

_SAFE_NS_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _sanitize_ns(namespace: str) -> str:
    cleaned = _SAFE_NS_RE.sub("_", namespace.strip() or "kv")
    return cleaned[:64]


def _buffer_view(buf: bytes | bytearray | memoryview | torch.Tensor) -> memoryview:
    if isinstance(buf, torch.Tensor):
        t = buf.detach()
        if t.device.type != "cpu":
            raise ValueError(f"KV adapter requires CPU buffer tensor, got {t.device}")
        if not t.is_contiguous():
            t = t.contiguous()
        return memoryview(t.reshape(-1).view(torch.uint8).numpy())
    if isinstance(buf, memoryview):
        return buf.cast("B")
    return memoryview(buf)


def _buffer_ptr_and_len(buf: bytearray | memoryview | torch.Tensor) -> tuple[int, int]:
    if isinstance(buf, torch.Tensor):
        t = buf.detach()
        if t.device.type != "cpu":
            raise ValueError(f"KV adapter requires CPU tensor, got {t.device}")
        if not t.is_contiguous():
            raise ValueError("KV adapter tensor buffer must be contiguous")
        return t.data_ptr(), t.numel() * t.element_size()
    if isinstance(buf, bytearray):
        arr = (c_char * len(buf)).from_buffer(buf)
        from ctypes import addressof

        return addressof(arr), len(buf)
    raise TypeError(f"Unsupported zero-copy buffer type: {type(buf)!r}")


@dataclass
class NamespaceStats:
    exists_calls: int = 0
    exists_keys: int = 0
    exists_hits: int = 0
    exists_s: float = 0.0
    get_calls: int = 0
    get_keys: int = 0
    get_hits: int = 0
    get_bytes: int = 0
    get_s: float = 0.0
    set_calls: int = 0
    set_keys: int = 0
    set_hits: int = 0
    set_bytes: int = 0
    set_s: float = 0.0
    del_calls: int = 0
    del_keys: int = 0
    del_hits: int = 0
    del_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "exists_calls": self.exists_calls,
            "exists_keys": self.exists_keys,
            "exists_hits": self.exists_hits,
            "exists_s": round(self.exists_s, 6),
            "get_calls": self.get_calls,
            "get_keys": self.get_keys,
            "get_hits": self.get_hits,
            "get_bytes": self.get_bytes,
            "get_s": round(self.get_s, 6),
            "set_calls": self.set_calls,
            "set_keys": self.set_keys,
            "set_hits": self.set_hits,
            "set_bytes": self.set_bytes,
            "set_s": round(self.set_s, 6),
            "del_calls": self.del_calls,
            "del_keys": self.del_keys,
            "del_hits": self.del_hits,
            "del_s": round(self.del_s, 6),
        }


class KVTelemetry:
    """Thread-safe operation and byte counters grouped by logical namespace."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._namespaces: dict[str, NamespaceStats] = {}

    def record(
        self,
        *,
        namespace: str,
        op: str,
        keys: int,
        hits: int,
        num_bytes: int,
        elapsed_s: float,
    ) -> None:
        with self._lock:
            st = self._namespaces.setdefault(namespace, NamespaceStats())
            if op == "exists":
                st.exists_calls += 1
                st.exists_keys += keys
                st.exists_hits += hits
                st.exists_s += elapsed_s
            elif op == "get":
                st.get_calls += 1
                st.get_keys += keys
                st.get_hits += hits
                st.get_bytes += num_bytes
                st.get_s += elapsed_s
            elif op == "set":
                st.set_calls += 1
                st.set_keys += keys
                st.set_hits += hits
                st.set_bytes += num_bytes
                st.set_s += elapsed_s
            elif op == "del":
                st.del_calls += 1
                st.del_keys += keys
                st.del_hits += hits
                st.del_s += elapsed_s

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_ns = {k: v.to_dict() for k, v in sorted(self._namespaces.items())}
        totals = {
            "exists_calls": sum(v["exists_calls"] for v in by_ns.values()),
            "exists_keys": sum(v["exists_keys"] for v in by_ns.values()),
            "exists_hits": sum(v["exists_hits"] for v in by_ns.values()),
            "get_calls": sum(v["get_calls"] for v in by_ns.values()),
            "get_keys": sum(v["get_keys"] for v in by_ns.values()),
            "get_hits": sum(v["get_hits"] for v in by_ns.values()),
            "get_bytes": sum(v["get_bytes"] for v in by_ns.values()),
            "get_s": round(sum(v["get_s"] for v in by_ns.values()), 6),
            "set_calls": sum(v["set_calls"] for v in by_ns.values()),
            "set_keys": sum(v["set_keys"] for v in by_ns.values()),
            "set_hits": sum(v["set_hits"] for v in by_ns.values()),
            "set_bytes": sum(v["set_bytes"] for v in by_ns.values()),
            "set_s": round(sum(v["set_s"] for v in by_ns.values()), 6),
            "del_calls": sum(v["del_calls"] for v in by_ns.values()),
            "del_keys": sum(v["del_keys"] for v in by_ns.values()),
            "del_hits": sum(v["del_hits"] for v in by_ns.values()),
        }
        return {"totals": totals, "by_namespace": by_ns}

    def reset(self) -> None:
        with self._lock:
            self._namespaces.clear()


class KVStorageAdapter(ABC):
    """Unified KV interface matching EIC mset/mget/mexist/mdel and HiCacheStorage v2 semantics."""

    backend_name: str = "base"

    def __init__(self) -> None:
        self.telemetry = KVTelemetry()
        self._tls = threading.local()

    @abstractmethod
    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        ...

    @abstractmethod
    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ...

    @abstractmethod
    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ...

    def _batch_delete(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        return [False] * len(keys)

    def batch_exists(self, keys: Sequence[str], *, namespace: str = "kv_cache") -> list[bool]:
        if not keys:
            return []
        t0 = time.perf_counter()
        res = self._batch_exists(keys, namespace=namespace)
        self.telemetry.record(
            namespace=namespace,
            op="exists",
            keys=len(keys),
            hits=sum(1 for x in res if x),
            num_bytes=0,
            elapsed_s=time.perf_counter() - t0,
        )
        return res

    def batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str = "kv_cache",
    ) -> list[bool]:
        if len(keys) != len(buffers):
            raise ValueError("keys and buffers length mismatch")
        if not keys:
            return []
        t0 = time.perf_counter()
        self._tls.last_get_bytes = None
        res = self._batch_get(keys, buffers, namespace=namespace)
        tls_bytes = getattr(self._tls, "last_get_bytes", None)
        self._tls.last_get_bytes = None
        moved = (
            int(tls_bytes)
            if tls_bytes is not None
            else sum(
                _buffer_view(buf).nbytes
                for ok, buf in zip(res, buffers, strict=True)
                if ok
            )
        )
        self.telemetry.record(
            namespace=namespace,
            op="get",
            keys=len(keys),
            hits=sum(1 for x in res if x),
            num_bytes=moved,
            elapsed_s=time.perf_counter() - t0,
        )
        return res

    def batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str = "kv_cache",
    ) -> list[bool]:
        if len(keys) != len(buffers):
            raise ValueError("keys and buffers length mismatch")
        if not keys:
            return []
        t0 = time.perf_counter()
        res = self._batch_set(keys, buffers, namespace=namespace)
        moved = sum(
            _buffer_view(buf).nbytes
            for ok, buf in zip(res, buffers, strict=True)
            if ok
        )
        self.telemetry.record(
            namespace=namespace,
            op="set",
            keys=len(keys),
            hits=sum(1 for x in res if x),
            num_bytes=moved,
            elapsed_s=time.perf_counter() - t0,
        )
        return res

    def batch_delete(self, keys: Sequence[str], *, namespace: str = "kv_cache") -> list[bool]:
        if not keys:
            return []
        t0 = time.perf_counter()
        res = self._batch_delete(keys, namespace=namespace)
        self.telemetry.record(
            namespace=namespace,
            op="del",
            keys=len(keys),
            hits=sum(1 for x in res if x),
            num_bytes=0,
            elapsed_s=time.perf_counter() - t0,
        )
        return res

    def put_blob(self, key: str, payload: bytes, *, namespace: str = "query_cache") -> bool:
        return self.batch_set([key], [payload], namespace=namespace)[0]

    def get_blob(
        self,
        key: str,
        *,
        max_bytes: int,
        namespace: str = "query_cache",
    ) -> bytes | None:
        buf = bytearray(max_bytes)
        if not self.batch_get([key], [buf], namespace=namespace)[0]:
            return None
        return bytes(buf)

    def stats(self) -> dict[str, Any]:
        return {"backend": self.backend_name, **self.telemetry.snapshot()}

    def reset_stats(self) -> None:
        self.telemetry.reset()

    def close(self) -> None:
        pass


class MemoryKVAdapter(KVStorageAdapter):
    """In-process KV store for fast unit tests and zero-disk baselines."""

    backend_name = "memory"

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str], bytes] = {}

    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        with self._lock:
            return [(namespace, k) in self._store for k in keys]

    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        out: list[bool] = []
        with self._lock:
            vals = [self._store.get((namespace, k)) for k in keys]
        actual_bytes = 0
        for data, buf in zip(vals, buffers, strict=True):
            if data is None:
                out.append(False)
                continue
            view = _buffer_view(buf)
            n = min(len(data), view.nbytes)
            view[:n] = data[:n]
            ok = len(data) <= view.nbytes
            if ok:
                actual_bytes += n
            out.append(ok)
        self._tls.last_get_bytes = actual_bytes
        return out

    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        items = [(k, bytes(_buffer_view(buf))) for k, buf in zip(keys, buffers, strict=True)]
        with self._lock:
            for k, raw in items:
                self._store[(namespace, k)] = raw
        return [True] * len(keys)

    def _batch_delete(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        with self._lock:
            return [self._store.pop((namespace, k), None) is not None for k in keys]


class PosixFileKVAdapter(KVStorageAdapter):
    """POSIX / EFS directory-sharded KV store driving real pread/pwrite/rename syscalls."""

    backend_name = "posix"

    def __init__(self, root: Path | str, *, fsync: bool = False) -> None:
        super().__init__()
        self.root = Path(root)
        self.fsync = bool(fsync)
        self.root.mkdir(parents=True, exist_ok=True)
        self._io_lock = threading.Lock()
        self.posix_ops = {"pread_ops": 0, "pwrite_ops": 0, "pread_bytes": 0, "pwrite_bytes": 0}

    def _path_for(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / _sanitize_ns(namespace) / digest[:2] / f"{digest}.kv"

    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        return [self._path_for(namespace, k).is_file() for k in keys]

    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        out: list[bool] = []
        r_ops = 0
        r_bytes = 0
        hit_bytes = 0
        for key, buf in zip(keys, buffers, strict=True):
            path = self._path_for(namespace, key)
            if not path.is_file():
                out.append(False)
                continue
            view = _buffer_view(buf)
            fd = os.open(path, os.O_RDONLY)
            try:
                sz = os.fstat(fd).st_size
                if sz > view.nbytes:
                    out.append(False)
                    continue
                off = 0
                while off < sz:
                    chunk = os.pread(fd, sz - off, off)
                    r_ops += 1
                    if not chunk:
                        break
                    r_bytes += len(chunk)
                    view[off : off + len(chunk)] = chunk
                    off += len(chunk)
                ok = off == sz
                if ok:
                    hit_bytes += off
                out.append(ok)
            finally:
                os.close(fd)
        with self._io_lock:
            self.posix_ops["pread_ops"] += r_ops
            self.posix_ops["pread_bytes"] += r_bytes
        self._tls.last_get_bytes = hit_bytes
        return out

    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        out: list[bool] = []
        w_ops = 0
        w_bytes = 0
        for key, buf in zip(keys, buffers, strict=True):
            target = self._path_for(namespace, key)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".tmp_{target.name}_{os.getpid()}_{threading.get_ident()}")
            view = _buffer_view(buf)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                off = 0
                total = view.nbytes
                while off < total:
                    written = os.pwrite(fd, view[off:], off)
                    w_ops += 1
                    if written <= 0:
                        raise OSError(f"Short pwrite on {tmp}")
                    w_bytes += written
                    off += written
                if self.fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, target)
            out.append(True)
        with self._io_lock:
            self.posix_ops["pwrite_ops"] += w_ops
            self.posix_ops["pwrite_bytes"] += w_bytes
        return out

    def _batch_delete(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        out: list[bool] = []
        for key in keys:
            p = self._path_for(namespace, key)
            try:
                p.unlink()
                out.append(True)
            except FileNotFoundError:
                out.append(False)
        return out

    def stats(self) -> dict[str, Any]:
        with self._io_lock:
            pio = dict(self.posix_ops)
        return {**super().stats(), "root": str(self.root), "posix_io": pio}


_EIC_BRIDGE_WORKER_CODE = r"""
import json, multiprocessing.shared_memory as shm, os, sys
import eic

cfg = json.loads(sys.argv[1])
client = eic.Client()
opt = eic.InitOption()
if cfg.get("log_dir"):
    os.makedirs(cfg["log_dir"], exist_ok=True)
    opt.log_dir = cfg["log_dir"]
opt.log_level = eic.LogLevel(int(cfg.get("log_level", 2)))
opt.transport_type = eic.TransportType(int(cfg.get("trans_type", 3)))
if cfg.get("flag_file"):
    opt.flag_file = cfg["flag_file"]
ret = client.init(cfg["instance_id"], cfg["endpoint"], opt)
if ret not in (0, eic.StatusCode.SUCCESS):
    sys.stderr.write(f"EIC init failed: {ret}\n")
    sys.exit(2)

mem = shm.SharedMemory(name=cfg["shm_name"])
base_mv = memoryview(mem.buf)
import ctypes
base_addr = ctypes.addressof((ctypes.c_char * len(base_mv)).from_buffer(base_mv))

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

send({"ready": True})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req["op"]
    if op == "close":
        break
    ns = req.get("ns", "")
    kvec = eic.StringVector()
    for k in req["keys"]:
        kvec.append(k)
    if op == "exists":
        eopt = eic.ExistOption()
        eopt.ns = ns
        code, outcome = client.mexist(kvec, eopt)
        ok = code == eic.StatusCode.SUCCESS
        hits = [s == eic.StatusCode.SUCCESS for s in outcome.status_codes] if hasattr(outcome, "status_codes") else [ok] * len(req["keys"])
        send({"ok": hits})
    elif op == "set":
        ivec = eic.IOBuffers()
        for off, sz in zip(req["offsets"], req["sizes"]):
            ivec.append(base_addr + off, sz, False)
        sopt = eic.SetOption()
        sopt.ns = ns
        sopt.ttl_second = int(req.get("ttl", -1))
        code, outcome = client.mset(kvec, ivec, sopt)
        hits = [s == eic.StatusCode.SUCCESS for s in outcome.status_codes] if code in (eic.StatusCode.SUCCESS, getattr(eic.StatusCode, "PARTIAL_FAILED", code)) else [False] * len(req["keys"])
        send({"ok": hits})
    elif op == "get":
        ivec = eic.IOBuffers()
        for off, sz in zip(req["offsets"], req["sizes"]):
            ivec.append(base_addr + off, sz, False)
        gopt = eic.GetOption()
        gopt.ns = ns
        code, _, outcome = client.mget(kvec, gopt, ivec)
        hits = [s == eic.StatusCode.SUCCESS for s in outcome.status_codes] if code in (eic.StatusCode.SUCCESS, getattr(eic.StatusCode, "PARTIAL_FAILED", code)) else [False] * len(req["keys"])
        send({"ok": hits})
    elif op == "del":
        dopt = eic.DelOption()
        dopt.ns = ns
        code, outcome = client.mdel(kvec, dopt)
        hits = [s == eic.StatusCode.SUCCESS for s in outcome.status_codes] if hasattr(outcome, "status_codes") else [code == eic.StatusCode.SUCCESS] * len(req["keys"])
        send({"ok": hits})
mem.close()
if hasattr(client, "deinit"):
    client.deinit()
"""


class EICKVAdapter(KVStorageAdapter):
    """Direct EIC KV SDK adapter (`mexist`/`mget`/`mset`/`mdel`) with optional cp311 shm bridge."""

    backend_name = "eic"

    def __init__(
        self,
        *,
        instance_id: str,
        endpoint: str,
        namespace: str = "",
        trans_type: int = 3,
        log_level: int = 2,
        log_dir: str = "/tmp/eic_kv_logs",
        flag_file: str = "",
        ttl_second: int = -1,
        python_bin: str | None = None,
        eic_pythonpath: str | None = None,
        eic_ld_library_path: str | None = None,
        shm_bytes: int = 64 << 20,
    ) -> None:
        super().__init__()
        self.instance_id = instance_id
        self.endpoint = endpoint
        self.default_ns = namespace
        self.ttl_second = int(ttl_second)
        self._lock = threading.Lock()
        self._eic = None
        self._client = None
        self._proc: subprocess.Popen[str] | None = None
        self._shm: shm.SharedMemory | None = None

        try:
            import eic  # type: ignore[import-not-found]

            self._eic = eic
            opt = eic.InitOption()
            os.makedirs(log_dir, exist_ok=True)
            opt.log_dir = log_dir
            opt.log_level = eic.LogLevel(log_level)
            opt.transport_type = eic.TransportType(trans_type)
            if flag_file:
                opt.flag_file = flag_file
            self._client = eic.Client()
            ret = self._client.init(instance_id, endpoint, opt)
            if ret not in (0, eic.StatusCode.SUCCESS):
                raise RuntimeError(f"EIC client init failed: ret={ret}")
        except ImportError:
            py_bin = python_bin or self._detect_py311()
            if py_bin is None:
                raise RuntimeError(
                    "Neither in-process `eic` module nor compatible Python 3.11 EIC runtime found."
                )
            self._shm = shm.SharedMemory(create=True, size=shm_bytes, name=f"ckpt_eic_{uuid.uuid4().hex[:12]}")
            env = os.environ.copy()
            eic_pp = eic_pythonpath or env.get("EIC_PYTHONPATH") or self._detect_eic_pythonpath()
            eic_lp = eic_ld_library_path or env.get("EIC_LD_LIBRARY_PATH") or self._detect_eic_libpath()
            if eic_pp:
                env["PYTHONPATH"] = f"{eic_pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else eic_pp
            if eic_lp:
                env["LD_LIBRARY_PATH"] = f"{eic_lp}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else eic_lp
            cfg = {
                "instance_id": instance_id,
                "endpoint": endpoint,
                "trans_type": trans_type,
                "log_level": log_level,
                "log_dir": log_dir,
                "flag_file": flag_file,
                "shm_name": self._shm.name,
            }
            self._proc = subprocess.Popen(
                [py_bin, "-u", "-c", _EIC_BRIDGE_WORKER_CODE, json.dumps(cfg)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert self._proc.stdout is not None
            ready_line = self._proc.stdout.readline()
            if not ready_line:
                self.close()
                raise RuntimeError("EIC subprocess bridge exited before ready")

    @staticmethod
    def _detect_py311() -> str | None:
        for cand in ("python3.11", "/usr/bin/python3.11"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return None

    @staticmethod
    def _detect_eic_pythonpath() -> str | None:
        cands = (
            Path.home() / "eic_cuda/build_cp311_pybind/pkg/build/lib",
            Path("/data00/home/chenkailun.c/eic_cuda/build_cp311_pybind/pkg/build/lib"),
        )
        for p in cands:
            if (p / "eic" / "__init__.py").is_file():
                return str(p)
        return None

    @staticmethod
    def _detect_eic_libpath() -> str | None:
        cands = (
            Path.home() / "eic_cuda/.eic_prebuilt_nocuda",
            Path("/data00/home/chenkailun.c/eic_cuda/.eic_prebuilt_nocuda"),
        )
        for p in cands:
            if (p / "libeic_client.so").is_file():
                return str(p)
        return None

    def _ns(self, namespace: str) -> str:
        return f"{self.default_ns}:{namespace}" if self.default_ns else namespace

    def _bridge_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("EIC subprocess bridge closed unexpectedly")
        return json.loads(line)

    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        ns = self._ns(namespace)
        if self._client is not None and self._eic is not None:
            eic = self._eic
            kvec = eic.StringVector()
            for k in keys:
                kvec.append(k)
            eopt = eic.ExistOption()
            eopt.ns = ns
            code, outcome = self._client.mexist(kvec, eopt)
            if hasattr(outcome, "status_codes") and len(outcome.status_codes) == len(keys):
                return [s == eic.StatusCode.SUCCESS for s in outcome.status_codes]
            return [code == eic.StatusCode.SUCCESS] * len(keys)
        with self._lock:
            return self._bridge_call({"op": "exists", "ns": ns, "keys": list(keys)})["ok"]

    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ns = self._ns(namespace)
        if self._client is not None and self._eic is not None:
            eic = self._eic
            kvec = eic.StringVector()
            ivec = eic.IOBuffers()
            staging: list[bytearray | None] = []
            for k, buf in zip(keys, buffers, strict=True):
                kvec.append(k)
                if isinstance(buf, memoryview):
                    arr = bytearray(buf.nbytes)
                    staging.append(arr)
                    ptr, sz = _buffer_ptr_and_len(arr)
                else:
                    staging.append(None)
                    ptr, sz = _buffer_ptr_and_len(buf)
                ivec.append(ptr, sz, False)
            gopt = eic.GetOption()
            gopt.ns = ns
            code, _, outcome = self._client.mget(kvec, gopt, ivec)
            partial = getattr(eic.StatusCode, "PARTIAL_FAILED", eic.StatusCode.SUCCESS)
            if code not in (eic.StatusCode.SUCCESS, partial):
                return [False] * len(keys)
            res = [s == eic.StatusCode.SUCCESS for s in outcome.status_codes]
            for ok, arr, buf in zip(res, staging, buffers, strict=True):
                if ok and arr is not None:
                    _buffer_view(buf)[:] = arr
            return res

        with self._lock:
            assert self._shm is not None
            offsets: list[int] = []
            sizes: list[int] = []
            cur = 0
            for buf in buffers:
                sz = _buffer_view(buf).nbytes
                if cur + sz > self._shm.size:
                    raise MemoryError(f"Batch get {cur + sz} exceeds EIC bridge shm {self._shm.size}")
                offsets.append(cur)
                sizes.append(sz)
                cur += sz
            res = self._bridge_call(
                {"op": "get", "ns": ns, "keys": list(keys), "offsets": offsets, "sizes": sizes}
            )["ok"]
            mv = memoryview(self._shm.buf)
            for ok, off, sz, buf in zip(res, offsets, sizes, buffers, strict=True):
                if ok:
                    _buffer_view(buf)[:sz] = mv[off : off + sz]
            return res

    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ns = self._ns(namespace)
        if self._client is not None and self._eic is not None:
            eic = self._eic
            kvec = eic.StringVector()
            ivec = eic.IOBuffers()
            hold: list[bytearray] = []
            for k, buf in zip(keys, buffers, strict=True):
                kvec.append(k)
                if isinstance(buf, (bytes, memoryview)):
                    arr = bytearray(_buffer_view(buf))
                    hold.append(arr)
                    ptr, sz = _buffer_ptr_and_len(arr)
                else:
                    ptr, sz = _buffer_ptr_and_len(buf)
                ivec.append(ptr, sz, False)
            sopt = eic.SetOption()
            sopt.ns = ns
            sopt.ttl_second = self.ttl_second
            code, outcome = self._client.mset(kvec, ivec, sopt)
            partial = getattr(eic.StatusCode, "PARTIAL_FAILED", eic.StatusCode.SUCCESS)
            if code not in (eic.StatusCode.SUCCESS, partial):
                return [False] * len(keys)
            return [s == eic.StatusCode.SUCCESS for s in outcome.status_codes]

        with self._lock:
            assert self._shm is not None
            mv = memoryview(self._shm.buf)
            offsets: list[int] = []
            sizes: list[int] = []
            cur = 0
            for buf in buffers:
                src = _buffer_view(buf)
                sz = src.nbytes
                if cur + sz > self._shm.size:
                    raise MemoryError(f"Batch set {cur + sz} exceeds EIC bridge shm {self._shm.size}")
                mv[cur : cur + sz] = src
                offsets.append(cur)
                sizes.append(sz)
                cur += sz
            return self._bridge_call(
                {
                    "op": "set",
                    "ns": ns,
                    "keys": list(keys),
                    "offsets": offsets,
                    "sizes": sizes,
                    "ttl": self.ttl_second,
                }
            )["ok"]

    def _batch_delete(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        ns = self._ns(namespace)
        if self._client is not None and self._eic is not None:
            eic = self._eic
            kvec = eic.StringVector()
            for k in keys:
                kvec.append(k)
            dopt = eic.DelOption()
            dopt.ns = ns
            code, outcome = self._client.mdel(kvec, dopt)
            if hasattr(outcome, "status_codes") and len(outcome.status_codes) == len(keys):
                return [s == eic.StatusCode.SUCCESS for s in outcome.status_codes]
            return [code == eic.StatusCode.SUCCESS] * len(keys)
        with self._lock:
            return self._bridge_call({"op": "del", "ns": ns, "keys": list(keys)})["ok"]

    def close(self) -> None:
        if self._client is not None:
            try:
                if hasattr(self._client, "deinit"):
                    self._client.deinit()
            except Exception:
                pass
            self._client = None
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass
            self._shm = None


class _SimHostKVCache:
    """Minimal HostKVCache shim satisfying SGLang HiCacheStorage backends on CPU."""

    def __init__(self, page_bytes: int, num_slots: int = 256) -> None:
        self.page_size = 1
        self.dtype = torch.uint8
        self.layout = "page_first"
        self.page_bytes = page_bytes
        self.num_slots = num_slots
        self.buffer = torch.empty((num_slots, page_bytes), dtype=torch.uint8, device="cpu")
        self._dummy = torch.empty((page_bytes,), dtype=torch.uint8, device="cpu")

    def get_data_page(self, index: int | torch.Tensor, flat: bool = False) -> torch.Tensor:
        idx = int(index.item() if isinstance(index, torch.Tensor) else index) % self.num_slots
        page = self.buffer[idx]
        return page if flat else page.unsqueeze(0)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return self._dummy

    def set_from_flat_data_page(self, index: int | torch.Tensor, data: torch.Tensor) -> None:
        idx = int(index.item() if isinstance(index, torch.Tensor) else index) % self.num_slots
        self.buffer[idx].copy_(data.reshape(-1)[: self.page_bytes])


class HiCacheKVAdapter(KVStorageAdapter):
    """Adapter delegating to SGLang `HiCacheStorage` (`eic`, `mooncake`, `hf3fs`, `file`, etc.)."""

    def __init__(
        self,
        backend_name: str,
        *,
        kv_page_bytes: int,
        model_name: str = "meta-sim",
        extra_config: dict[str, Any] | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig, PoolName, PoolTransfer
        from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

        self.backend_name = f"hicache:{backend_name}"
        self._PoolName = PoolName
        self._PoolTransfer = PoolTransfer
        self._host_pool = _SimHostKVCache(page_bytes=kv_page_bytes)
        cfg = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=True,
            is_page_first_layout=True,
            model_name=model_name,
            extra_config=extra_config or {},
        )
        cls = StorageBackendFactory._registry[backend_name]["loader"]()
        self._backend = cls(cfg, self._host_pool)
        if hasattr(self._backend, "register_mem_pool_host"):
            self._backend.register_mem_pool_host(self._host_pool)
        if hasattr(self._backend, "register_mem_host_pool_v2"):
            self._backend.register_mem_host_pool_v2(self._host_pool, PoolName.KV)

    @staticmethod
    def _ns_keys(namespace: str, keys: Sequence[str]) -> list[str]:
        return [f"{namespace}/{k}" for k in keys]

    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        ns_keys = self._ns_keys(namespace, keys)
        res = self._backend.batch_exists_v2(ns_keys)
        hits = int(res.kv_hit_pages)
        return [i < hits for i in range(len(keys))]

    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ns_keys = self._ns_keys(namespace, keys)
        n = len(ns_keys)
        indices = torch.arange(n, dtype=torch.int64) % self._host_pool.num_slots
        tx = self._PoolTransfer(name=self._PoolName.KV, host_indices=indices, keys=ns_keys)
        res_map = self._backend.batch_get_v2([tx])
        res = res_map.get(self._PoolName.KV.value, res_map.get("kv", [False] * n))
        for i, (ok, buf) in enumerate(zip(res, buffers, strict=True)):
            if ok:
                src = self._host_pool.buffer[int(indices[i].item())].numpy()
                view = _buffer_view(buf)
                take = min(view.nbytes, src.nbytes)
                view[:take] = src[:take]
        return [bool(x) for x in res]

    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        ns_keys = self._ns_keys(namespace, keys)
        n = len(ns_keys)
        indices = torch.arange(n, dtype=torch.int64) % self._host_pool.num_slots
        for i, buf in enumerate(buffers):
            view = _buffer_view(buf)
            take = min(view.nbytes, self._host_pool.page_bytes)
            dst = self._host_pool.buffer[int(indices[i].item())].numpy()
            dst[:take] = view[:take]
        tx = self._PoolTransfer(name=self._PoolName.KV, host_indices=indices, keys=ns_keys)
        res_map = self._backend.batch_set_v2([tx])
        res = res_map.get(self._PoolName.KV.value, res_map.get("kv", [True] * n))
        return [bool(x) for x in res]


class MooncakeKVAdapter(KVStorageAdapter):
    """Adapter calling `mooncake.store.MooncakeDistributedStore` directly."""

    backend_name = "mooncake"

    def __init__(
        self,
        *,
        master_server_address: str = "127.0.0.1:50051",
        protocol: str = "tcp",
        metadata_server: str = "127.0.0.1:8080/metadata",
        local_hostname: str = "127.0.0.1",
        global_segment_size: int = 256 << 20,
        local_buffer_size: int = 64 << 20,
    ) -> None:
        super().__init__()
        from mooncake.store import MooncakeDistributedStore

        self._store = MooncakeDistributedStore()
        rc = self._store.setup(
            local_hostname,
            metadata_server,
            global_segment_size,
            local_buffer_size,
            protocol,
            "",
            master_server_address,
        )
        if rc != 0:
            raise RuntimeError(f"MooncakeDistributedStore setup failed: rc={rc}")

    @staticmethod
    def _k(namespace: str, key: str) -> str:
        return f"{namespace}:{key}"

    def _batch_exists(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        return [self._store.isExist(self._k(namespace, k)) == 1 for k in keys]

    def _batch_get(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        out: list[bool] = []
        actual_bytes = 0
        for k, buf in zip(keys, buffers, strict=True):
            raw = self._store.get_buffer(self._k(namespace, k))
            if raw is None:
                out.append(False)
                continue
            view = _buffer_view(buf)
            take = min(len(raw), view.nbytes)
            view[:take] = bytes(raw)[:take]
            ok = len(raw) <= view.nbytes
            if ok:
                actual_bytes += take
            out.append(ok)
        self._tls.last_get_bytes = actual_bytes
        return out

    def _batch_set(
        self,
        keys: Sequence[str],
        buffers: Sequence[bytes | bytearray | memoryview | torch.Tensor],
        *,
        namespace: str,
    ) -> list[bool]:
        out: list[bool] = []
        for k, buf in zip(keys, buffers, strict=True):
            rc = self._store.put(self._k(namespace, k), bytes(_buffer_view(buf)))
            out.append(rc == 0)
        return out

    def _batch_delete(self, keys: Sequence[str], *, namespace: str) -> list[bool]:
        return [self._store.remove(self._k(namespace, k)) == 0 for k in keys]


class QueryCacheStore:
    """Upper-layer Prompt/Query result cache backed by any KVStorageAdapter."""

    def __init__(
        self,
        adapter: KVStorageAdapter,
        *,
        namespace: str = "query_cache",
        max_payload_bytes: int = 4 << 20,
        enabled: bool = True,
    ) -> None:
        self.adapter = adapter
        self.namespace = namespace
        self.max_payload_bytes = max_payload_bytes
        self.enabled = enabled
        self._lock = threading.Lock()
        self.queries = 0
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.hit_bytes = 0
        self.write_bytes = 0

    @staticmethod
    def build_key(
        *,
        model_name: str,
        weight_version: str,
        kv_namespace: str | None,
        prompt_sig: str,
    ) -> str:
        raw = f"{model_name}|wv={weight_version}|ns={kv_namespace or ''}|{prompt_sig}"
        return "q:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._lock:
            self.queries += 1
        exists = self.adapter.batch_exists([key], namespace=self.namespace)[0]
        if not exists:
            with self._lock:
                self.misses += 1
            return None
        buf = bytearray(self.max_payload_bytes)
        # Note: PosixFileKVAdapter/MemoryKVAdapter read exact object size up to max_payload_bytes;
        # embed a 4-byte little-endian length frame to support fixed-size buffers seamlessly.
        if not self.adapter.batch_get([key], [buf], namespace=self.namespace)[0]:
            with self._lock:
                self.misses += 1
            return None
        length = int.from_bytes(buf[:4], "little")
        if length == 0 or 4 + length > len(buf):
            with self._lock:
                self.misses += 1
            return None
        try:
            obj = json.loads(bytes(buf[4 : 4 + length]).decode("utf-8"))
        except Exception:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
            self.hit_bytes += 4 + length
        return obj

    def store(self, key: str, value: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        framed = len(raw).to_bytes(4, "little") + raw
        ok = self.adapter.batch_set([key], [framed], namespace=self.namespace)[0]
        if ok:
            with self._lock:
                self.writes += 1
                self.write_bytes += len(framed)
        return ok

    def stats(self) -> dict[str, Any]:
        with self._lock:
            q, h, m, w, hb, wb = (
                self.queries,
                self.hits,
                self.misses,
                self.writes,
                self.hit_bytes,
                self.write_bytes,
            )
        return {
            "enabled": self.enabled,
            "namespace": self.namespace,
            "queries": q,
            "hits": h,
            "misses": m,
            "writes": w,
            "hit_bytes": hb,
            "write_bytes": wb,
            "hit_rate": round(h / q, 4) if q else 0.0,
        }


def make_kv_adapter(
    kind: str = "posix",
    *,
    root: Path | str | None = None,
    fsync: bool = False,
    kv_page_bytes: int = 65536,
    eic_instance_id: str = "default",
    eic_endpoint: str = "127.0.0.1:8080",
    eic_namespace: str = "",
    eic_flag_file: str = "",
    mooncake_master: str = "127.0.0.1:50051",
    extra_config: dict[str, Any] | None = None,
) -> KVStorageAdapter:
    if kind == "memory":
        return MemoryKVAdapter()
    if kind == "posix":
        if root is None:
            raise ValueError("posix KV adapter requires root path")
        return PosixFileKVAdapter(root, fsync=fsync)
    if kind == "eic":
        return EICKVAdapter(
            instance_id=eic_instance_id,
            endpoint=eic_endpoint,
            namespace=eic_namespace,
            flag_file=eic_flag_file,
        )
    if kind.startswith("hicache:"):
        sub = kind.split(":", 1)[1]
        return HiCacheKVAdapter(sub, kv_page_bytes=kv_page_bytes, extra_config=extra_config)
    if kind == "mooncake":
        return MooncakeKVAdapter(master_server_address=mooncake_master)
    raise ValueError(f"Unsupported KV backend kind: {kind!r}")


def fill_kv_page(key: str, buf: bytearray | memoryview, *, verify_pattern: bool) -> None:
    """Fill a bounded KV staging page using deterministic SplitMix64 or fast cyclic pattern."""
    view = _buffer_view(buf)
    if verify_pattern:
        view[:] = deterministic_bytes(key, 0, view.nbytes)
    else:
        # Fast pattern avoiding zero-page dedup in distributed storage.
        seed = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        unit = seed * 8  # 64 B
        n = view.nbytes
        q, r = divmod(n, 64)
        mv = view
        if q:
            mv[: q * 64] = unit * q
        if r:
            mv[q * 64 :] = unit[:r]
