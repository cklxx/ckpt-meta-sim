"""Meta-operator compute substrate for executing unmodified PyTorch/Miles code on pure CPU.

Combines three nested dispatch modes:
  1. ``FakeTensorMode(allow_non_fake_inputs=True)`` for zero-memory meta shape/dtype/autograd execution.
  2. ``CudaToCpuFunctionMode(TorchFunctionMode)`` redirecting CUDA device placements/casts to CPU.
  3. ``FakeScalarDispatchMode(TorchDispatchMode)`` resolving data-dependent scalar ops safely.

Paired with dual-backend distributed hooks (real ``gloo`` control plane + ``FakeProcessGroup``
tensor collectives), header-only ``safetensors`` FakeTensor loading, shared-parameter identity
preservation (``tie_word_embeddings``), and a bounded staging ring buffer for DCP writes.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
import sys
import threading
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch._subclasses.fake_tensor as _ft_mod
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh as _orig_init_device_mesh
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

try:
    import torch.testing._internal.distributed.fake_pg  # noqa: F401 - registers "fake" backend
except Exception:  # pragma: no cover
    pass

_PAUSE_DEPTH = 0
_FAKE_PG_CACHE: dict[tuple[Any, ...], Any] = {}
_HOOKS_INSTALLED = False
_HOOK_CONFIG: dict[str, Any] = {
    "world_size": 1,
    "local_rank": 0,
    "ring_mib": 16,
    "save_pattern": "zero",
}
_RING_TLS = threading.local()
_REGISTERED_CUSTOM_FAKES: dict[str, Callable[..., Any]] = {}


@contextlib.contextmanager
def pause_meta_modes():
    """Temporarily suspend FakeTensorMode and Meta-operator dispatch modes."""
    global _PAUSE_DEPTH
    _PAUSE_DEPTH += 1
    try:
        with _ft_mod.unset_fake_temporarily():
            yield
    finally:
        _PAUSE_DEPTH -= 1


def _norm_dev(dev: Any, *, allow_int: bool = False) -> Any:
    if isinstance(dev, torch.device) and dev.type == "cuda":
        return torch.device("cpu")
    if isinstance(dev, str) and dev.startswith("cuda"):
        return torch.device("cpu")
    if allow_int and isinstance(dev, int) and not isinstance(dev, bool):
        return torch.device("cpu")
    return dev


def _get_staging_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Materialize a real CPU tensor for storage writes using a bounded reusable ring buffer.

    Uses ``torch.frombuffer`` over a sliced ``memoryview`` so ``tensor.untyped_storage().nbytes()``
    matches the exact tensor byte size (preventing ``torch.save`` from serializing the full ring).
    """
    numel = 1
    for dim in shape:
        numel *= int(dim)
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size
    pattern = str(_HOOK_CONFIG.get("save_pattern", "zero"))
    ring_bytes = max(0, int(_HOOK_CONFIG.get("ring_mib", 16))) * (1024 * 1024)

    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")

    if ring_bytes > 0 and nbytes <= ring_bytes:
        buf: bytearray | None = getattr(_RING_TLS, "buf", None)
        cur_pat: str | None = getattr(_RING_TLS, "pattern", None)
        if buf is None or len(buf) != ring_bytes or cur_pat != pattern:
            buf = bytearray(ring_bytes)
            if pattern == "fast":
                slab = bytes(range(256))
                q, r = divmod(ring_bytes, 256)
                buf[: q * 256] = slab * q
                if r:
                    buf[q * 256 :] = slab[:r]
            _RING_TLS.buf = buf
            _RING_TLS.mv = memoryview(buf)
            _RING_TLS.pattern = pattern
        mv: memoryview = _RING_TLS.mv
        return torch.frombuffer(mv[:nbytes], dtype=dtype).view(shape)

    # Single tensor larger than ring_bytes: transient allocation freed after write item finishes.
    if pattern == "fast":
        out = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        out.fill_(0x5A)
        return out.view(dtype).view(shape)
    return torch.zeros(shape, dtype=dtype, device="cpu")


class CudaToCpuFunctionMode(TorchFunctionMode):
    """Redirect CUDA device specs and casts to CPU while active under FakeTensorMode."""

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        if _PAUSE_DEPTH > 0:
            return func(*args, **(kwargs or {}))
        kwargs = {} if kwargs is None else dict(kwargs)
        if func is torch.device:
            if args and (
                (isinstance(args[0], str) and args[0].startswith("cuda"))
                or (isinstance(args[0], torch.device) and args[0].type == "cuda")
            ):
                return torch.device("cpu")
            return func(*args, **kwargs)
        if func is torch.tensor and args and isinstance(args[0], (list, tuple)):
            seq = args[0]
            if any(isinstance(x, FakeTensor) for x in seq):
                target_dtype = kwargs.get("dtype")
                if target_dtype is None:
                    dtypes = [
                        x.dtype
                        if isinstance(x, torch.Tensor)
                        else (torch.float32 if isinstance(x, float) else torch.int64)
                        for x in seq
                    ]
                    target_dtype = dtypes[0]
                    for dt in dtypes[1:]:
                        target_dtype = torch.promote_types(target_dtype, dt)
                items = [
                    (
                        x.to(dtype=target_dtype, device="cpu")
                        if isinstance(x, torch.Tensor)
                        else torch.tensor(x, dtype=target_dtype, device="cpu")
                    ).reshape(())
                    for x in seq
                ]
                return torch.stack(items)
        if func is torch.Tensor.cuda:
            t = args[0]
            return torch.Tensor.to(t, "cpu", non_blocking=bool(kwargs.get("non_blocking", False)))
        if "device" in kwargs:
            kwargs["device"] = _norm_dev(kwargs["device"], allow_int=True)
        if func is torch.Tensor.to:
            new_args = tuple(
                _norm_dev(
                    a,
                    allow_int=(
                        i == 0
                        and len(args) > 1
                        and args[0] is not None
                        and not isinstance(a, torch.dtype)
                    )
                    or isinstance(a, int),
                )
                if i > 0
                else a
                for i, a in enumerate(args)
            )
            return func(*new_args, **kwargs)
        if any(
            (isinstance(a, torch.device) and a.type == "cuda")
            or (isinstance(a, str) and a.startswith("cuda"))
            for a in args
        ):
            new_args = tuple(_norm_dev(a) for a in args)
            return func(*new_args, **kwargs)
        return func(*args, **kwargs)


class FakeScalarDispatchMode(TorchDispatchMode):
    """Resolve data-dependent scalar ATen ops safely on FakeTensors."""

    def __init__(
        self,
        *,
        scalar_bool: bool = True,
        scalar_int: int = 1,
        scalar_float: float = 1.0,
    ) -> None:
        super().__init__()
        self._scalar_bool = bool(scalar_bool)
        self._scalar_int = int(scalar_int)
        self._scalar_float = float(scalar_float)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if _PAUSE_DEPTH > 0:
            return func(*args, **kwargs)
        if func is torch.ops.aten._local_scalar_dense.default and args and isinstance(args[0], FakeTensor):
            t = args[0]
            if t.dtype == torch.bool:
                return self._scalar_bool
            if not t.dtype.is_floating_point:
                return self._scalar_int
            return self._scalar_float
        if func is torch.ops.aten.equal.default and any(isinstance(a, FakeTensor) for a in args[:2]):
            return True
        if func is torch.ops.aten._assert_async.msg and args and isinstance(args[0], FakeTensor):
            return None
        return func(*args, **kwargs)


def register_meta_fake_op(op_name: str, fake_fn: Callable[..., Any]) -> bool:
    """Register a fake/meta implementation for a custom torch.library operator."""
    _REGISTERED_CUSTOM_FAKES[op_name] = fake_fn
    try:
        torch.library.register_fake(op_name, fake_fn, allow_override=True)
        return True
    except TypeError:
        try:
            torch.library.register_fake(op_name, fake_fn)
            return True
        except Exception:
            return False
    except Exception:
        return False


def get_registered_meta_fake_ops() -> dict[str, Callable[..., Any]]:
    """Return a copy of custom fake ops registered through ``register_meta_fake_op``."""
    return dict(_REGISTERED_CUSTOM_FAKES)


def _has_fake_tensor(t: Any) -> bool:
    return (
        isinstance(t, FakeTensor)
        or _ft_mod.is_fake(t)
        or (
            isinstance(t, torch.Tensor)
            and (isinstance(t.data, FakeTensor) or _ft_mod.is_fake(t.data))
        )
    )


def _de_fake_tree(obj: Any) -> Any:
    if _ft_mod.is_fake(obj) or isinstance(obj, FakeTensor):
        return torch.zeros(tuple(obj.shape), dtype=obj.dtype, device="cpu")
    if isinstance(obj, dict):
        return {k: _de_fake_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_de_fake_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_de_fake_tree(v) for v in obj)
    return obj


def _install_safetensors_header_proxy() -> None:
    try:
        import safetensors
        import safetensors.torch as st_torch
    except ImportError:
        return

    st_dtypes = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    if hasattr(torch, "float8_e4m3fn"):
        st_dtypes["F8_E4M3"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        st_dtypes["F8_E5M2"] = torch.float8_e5m2

    class _MetaSafeOpenProxy:
        def __init__(self, real_f: Any) -> None:
            self._f = real_f

        def __enter__(self) -> _MetaSafeOpenProxy:
            self._f.__enter__()
            return self

        def __exit__(self, *a: Any) -> Any:
            return self._f.__exit__(*a)

        def keys(self) -> Any:
            return self._f.keys()

        def metadata(self) -> Any:
            return self._f.metadata()

        def get_slice(self, key: str) -> Any:
            return self._f.get_slice(key)

        def get_tensor(self, key: str) -> torch.Tensor:
            if (
                _PAUSE_DEPTH > 0
                or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
            ):
                return self._f.get_tensor(key)
            sl = self._f.get_slice(key)
            dt = st_dtypes[sl.get_dtype()]
            return torch.empty(tuple(sl.get_shape()), dtype=dt, device="cpu")

        def get_tensors(self) -> dict[str, torch.Tensor]:
            if (
                _PAUSE_DEPTH > 0
                or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
            ):
                if hasattr(self._f, "get_tensors"):
                    return self._f.get_tensors()
                return {k: self._f.get_tensor(k) for k in self._f.keys()}
            return {k: self.get_tensor(k) for k in self._f.keys()}

        def __getattr__(self, name: str) -> Any:
            return getattr(self._f, name)

    orig_safe_open = safetensors.safe_open

    @functools.wraps(orig_safe_open)
    def _meta_safe_open(*a: Any, **kw: Any) -> Any:
        real_f = orig_safe_open(*a, **kw)
        if _PAUSE_DEPTH > 0:
            return real_f
        return _MetaSafeOpenProxy(real_f)

    safetensors.safe_open = _meta_safe_open
    st_torch.safe_open = _meta_safe_open
    if "transformers.modeling_utils" in sys.modules:
        sys.modules["transformers.modeling_utils"].safe_open = _meta_safe_open

    orig_st_load_file = st_torch.load_file

    @functools.wraps(orig_st_load_file)
    def _meta_st_load_file(filename: Any, device: str | int = "cpu") -> dict[str, torch.Tensor]:
        if (
            _PAUSE_DEPTH > 0
            or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
        ):
            return orig_st_load_file(filename, device=device)
        with _meta_safe_open(filename, framework="pt", device=device) as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    st_torch.load_file = _meta_st_load_file


def install_meta_compute_hooks(
    world_size: int = 1,
    local_rank: int = 0,
    *,
    ring_mib: int = 16,
    save_pattern: str = "zero",
    device_name: str = "NVIDIA H20",
    total_memory_mib: int = 97871,
) -> None:
    """Idempotently install Meta-operator runtime hooks for pure-CPU execution."""
    global _HOOKS_INSTALLED
    _HOOK_CONFIG["world_size"] = max(1, int(world_size))
    _HOOK_CONFIG["local_rank"] = max(0, int(local_rank))
    _HOOK_CONFIG["ring_mib"] = max(0, int(ring_mib))
    _HOOK_CONFIG["save_pattern"] = str(save_pattern)
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    _ft_mod.init_gpu_context = lambda device: None

    # 1. Preserve shared Parameter identity (e.g. tie_word_embeddings) across Module._apply.
    orig_module_apply = torch.nn.Module._apply
    apply_state = threading.local()

    def _tie_preserving_apply(self: torch.nn.Module, fn: Callable[..., Any], recurse: bool = True):
        depth = getattr(apply_state, "depth", 0)
        is_top = depth == 0
        shared_groups: list[list[tuple[torch.nn.Module, str]]] = []
        if is_top and recurse:
            by_id: dict[int, list[tuple[torch.nn.Module, str]]] = {}
            for m in self.modules():
                for k, p in m._parameters.items():
                    if p is not None:
                        by_id.setdefault(id(p), []).append((m, k))
            shared_groups = [locs for locs in by_id.values() if len(locs) > 1]
        apply_state.depth = depth + 1
        try:
            res = orig_module_apply(self, fn, recurse=recurse)
        finally:
            apply_state.depth = depth
        if shared_groups:
            for locs in shared_groups:
                m0, k0 = locs[0]
                canonical = m0._parameters.get(k0)
                if canonical is not None:
                    for m_other, k_other in locs[1:]:
                        m_other._parameters[k_other] = canonical
        return res

    torch.nn.Module._apply = _tie_preserving_apply  # type: ignore[method-assign]

    # 2. Safe swap_tensors when FakeTensor parameters are swapped by FSDP2 / HF wrappers.
    orig_swap = torch.utils.swap_tensors

    def _safe_swap(t1: Any, t2: Any) -> Any:
        if _has_fake_tensor(t1) or _has_fake_tensor(t2):
            if isinstance(t1, torch.nn.Parameter):
                t1.data = t2.data
                return None
        try:
            return orig_swap(t1, t2)
        except RuntimeError as exc:
            if "weakref" in str(exc) and isinstance(t1, torch.Tensor):
                t1.data = t2.data
                return None
            raise

    torch.utils.swap_tensors = _safe_swap

    # 3. Virtual CUDA runtime API so CPU-only nodes run unmodified CUDA training stacks.
    torch.cuda._lazy_init = lambda: None
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: int(_HOOK_CONFIG["world_size"])
    torch.cuda.current_device = lambda: int(_HOOK_CONFIG["local_rank"])
    torch.cuda.set_device = lambda d: None
    torch.cuda.synchronize = lambda *a, **kw: None
    torch.cuda.empty_cache = lambda: None
    torch.cuda.is_current_stream_capturing = lambda: False
    dummy_stream = types.SimpleNamespace(
        device_type="cuda",
        wait_stream=lambda *a, **kw: None,
        record_stream=lambda *a, **kw: None,
        wait_event=lambda *a, **kw: None,
        synchronize=lambda: None,
        cuda_stream=0,
    )
    torch.cuda.current_stream = lambda *a, **kw: dummy_stream
    torch.cuda.default_stream = torch.cuda.current_stream
    torch.cuda.stream = lambda s=None: contextlib.nullcontext()
    torch.cuda.max_memory_allocated = lambda *a, **kw: 0
    torch.cuda.max_memory_reserved = lambda *a, **kw: 0
    torch.cuda.memory_allocated = lambda *a, **kw: 0
    torch.cuda.memory_reserved = lambda *a, **kw: 0
    torch.cuda.reset_peak_memory_stats = lambda *a, **kw: None
    torch.cuda.get_device_name = lambda *a, **kw: device_name
    torch.cuda.get_device_capability = lambda *a, **kw: (9, 0)
    torch.cuda.get_device_properties = lambda *a, **kw: types.SimpleNamespace(
        name=device_name,
        major=9,
        minor=0,
        total_memory=int(total_memory_mib) * 1024 * 1024,
        multi_processor_count=78,
        pci_domain_id=0,
        pci_bus_id=0,
        pci_device_id=int(_HOOK_CONFIG["local_rank"]),
    )
    torch.cuda.get_rng_state_all = lambda: [
        torch.zeros(64, dtype=torch.uint8) for _ in range(int(_HOOK_CONFIG["world_size"]))
    ]
    torch.cuda.set_rng_state_all = lambda *a, **kw: None
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "current_device_index"):
        torch.accelerator.current_device_index = lambda: int(_HOOK_CONFIG["local_rank"])

    orig_autocast = torch.autocast

    class _CpuAutocastProxy(orig_autocast):
        def __init__(self, device_type: str, *args: Any, **kwargs: Any) -> None:
            if device_type == "cuda":
                device_type = "cpu"
            super().__init__(device_type, *args, **kwargs)

    torch.autocast = _CpuAutocastProxy  # type: ignore[misc]

    # 4. Dual-backend distributed hooks: real Gloo control plane + FakeProcessGroup tensor mesh.
    import torch.distributed.device_mesh as dm_mod

    orig_dm_init = DeviceMesh.__init__
    raw_dm_from_group = inspect.getattr_static(DeviceMesh, "from_group")
    is_from_group_static = isinstance(raw_dm_from_group, staticmethod)
    is_from_group_cls = isinstance(raw_dm_from_group, classmethod)
    orig_dm_from_group = (
        raw_dm_from_group.__func__ if (is_from_group_static or is_from_group_cls) else raw_dm_from_group
    )

    @functools.wraps(orig_dm_init)
    def _meta_dm_init(self: Any, device_type: str, mesh: Any, *a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            if device_type == "cuda":
                device_type = "cpu"
            if isinstance(mesh, FakeTensor):
                mesh = torch.arange(mesh.numel(), dtype=mesh.dtype).reshape(tuple(mesh.shape))
            return orig_dm_init(self, device_type, mesh, *a, **kw)

    DeviceMesh.__init__ = _meta_dm_init  # type: ignore[method-assign]

    @functools.wraps(orig_dm_from_group)
    def _meta_dm_from_group(*a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            return orig_dm_from_group(*a, **kw)

    DeviceMesh.from_group = (  # type: ignore[assignment]
        staticmethod(_meta_dm_from_group)
        if is_from_group_static
        else (classmethod(_meta_dm_from_group) if is_from_group_cls else _meta_dm_from_group)
    )

    def _meta_init_device_mesh(
        device_type: str, mesh_shape: tuple[int, ...], *, mesh_dim_names: Any = None
    ) -> DeviceMesh:
        if device_type == "cuda":
            with pause_meta_modes():
                key = ("fake_world", tuple(mesh_shape), tuple(mesh_dim_names or ()))
                pg = _FAKE_PG_CACHE.get(key)
                if pg is None:
                    pg = dist.new_group(backend="fake")
                    _FAKE_PG_CACHE[key] = pg
                return DeviceMesh.from_group(pg, "cpu", mesh_dim_names=mesh_dim_names)
        with pause_meta_modes():
            return _orig_init_device_mesh(device_type, mesh_shape, mesh_dim_names=mesh_dim_names)

    dm_mod.init_device_mesh = _meta_init_device_mesh

    orig_init_pg = dist.init_process_group

    @functools.wraps(orig_init_pg)
    def _meta_init_pg(*a: Any, **kw: Any) -> Any:
        if "backend" in kw and isinstance(kw["backend"], str) and "nccl" in kw["backend"]:
            kw["backend"] = kw["backend"].replace("nccl", "gloo")
        elif a and isinstance(a[0], str) and "nccl" in a[0]:
            a = (a[0].replace("nccl", "gloo"), *a[1:])
        return orig_init_pg(*a, **kw)

    dist.init_process_group = _meta_init_pg

    for attr in (
        "broadcast_object_list",
        "all_gather_object",
        "gather_object",
        "scatter_object_list",
        "_object_to_tensor",
        "_tensor_to_object",
    ):
        if not hasattr(c10d, attr):
            continue
        orig_fn = getattr(c10d, attr)

        @functools.wraps(orig_fn)
        def _c10d_wrapped(*a: Any, _orig: Any = orig_fn, **kw: Any) -> Any:
            with pause_meta_modes():
                return _orig(*a, **kw)

        setattr(c10d, attr, _c10d_wrapped)
        if hasattr(dist, attr):
            setattr(dist, attr, _c10d_wrapped)

    # 5. Real host coordinates for DTensor shard offsets so shard layouts match GPU 1:1.
    import torch.distributed.tensor._utils as dtensor_utils

    for mod, attr in (
        (DeviceMesh, "_sym_get_coordinate"),
        (DeviceMesh, "get_coordinate"),
        (DeviceMesh, "_compute_coordinate_on_dim"),
        (DeviceMesh, "_compute_coordinates_from_mesh"),
        (dtensor_utils, "compute_local_shape_and_global_offset"),
        (dtensor_utils, "_compute_local_shape_and_global_offset"),
    ):
        if hasattr(mod, attr):
            raw_attr = inspect.getattr_static(mod, attr)
            is_static = isinstance(raw_attr, staticmethod)
            is_cls = isinstance(raw_attr, classmethod)
            orig_coord = raw_attr.__func__ if (is_static or is_cls) else getattr(mod, attr)

            @functools.wraps(orig_coord)
            def _real_coord_fn(*a: Any, _orig: Any = orig_coord, **kw: Any) -> Any:
                with pause_meta_modes():
                    return _orig(*a, **kw)

            wrapped: Any = (
                staticmethod(_real_coord_fn)
                if is_static
                else (classmethod(_real_coord_fn) if is_cls else _real_coord_fn)
            )
            setattr(mod, attr, wrapped)

    # 6. Storage write materialization using bounded reusable staging ring buffer.
    orig_torch_save = torch.save
    orig_torch_load = torch.load

    @functools.wraps(orig_torch_save)
    def _wrapped_torch_save(*a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            if a:
                a = (_de_fake_tree(a[0]), *a[1:])
            elif "obj" in kw:
                kw = {**kw, "obj": _de_fake_tree(kw["obj"])}
            return orig_torch_save(*a, **kw)

    @functools.wraps(orig_torch_load)
    def _wrapped_torch_load(*a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            return orig_torch_load(*a, **kw)

    torch.save = _wrapped_torch_save
    torch.load = _wrapped_torch_load

    orig_resolve_data = DefaultSavePlanner.resolve_data

    def _meta_resolve_data(self: Any, write_item: Any) -> Any:
        out = orig_resolve_data(self, write_item)
        if isinstance(out, FakeTensor):
            with pause_meta_modes():
                return _get_staging_tensor(tuple(out.shape), out.dtype)
        return out

    DefaultSavePlanner.resolve_data = _meta_resolve_data  # type: ignore[method-assign]

    # 7. Zero-memory safetensors header-only FakeTensor loading.
    _install_safetensors_header_proxy()


@contextlib.contextmanager
def meta_compute_context(
    *,
    scalar_bool: bool = True,
    scalar_int: int = 1,
    scalar_float: float = 1.0,
):
    """Run arbitrary PyTorch/Miles code under nested FakeTensor + CUDA redirect + scalar dispatch."""
    with (
        FakeTensorMode(allow_non_fake_inputs=True),
        CudaToCpuFunctionMode(),
        FakeScalarDispatchMode(
            scalar_bool=scalar_bool,
            scalar_int=scalar_int,
            scalar_float=scalar_float,
        ),
    ):
        yield
