"""Unit and multi-rank distributed tests for the Meta-operator compute substrate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from ckpt_meta_sim.meta_operator import (
    get_registered_meta_fake_ops,
    register_meta_fake_op,
)
from ckpt_meta_sim.miles_integration.native_fsdp_align import (
    compare_checkpoint_dirs,
    compare_miles_callwatch,
)


def _run_py_isolated(code: str, *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_COMPILE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def test_meta_operator_cuda_redirect_tied_weights_and_step() -> None:
    _run_py_isolated(
        """
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor
from ckpt_meta_sim.meta_operator import install_meta_compute_hooks, meta_compute_context

class TiedMiniLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.proj(self.embed(input_ids)))
        return self.lm_head(h)

install_meta_compute_hooks(world_size=2, local_rank=0, ring_mib=4, save_pattern="zero")
with meta_compute_context():
    assert torch.cuda.is_available() is True
    assert torch.cuda.device_count() == 2

    model = TiedMiniLM().to("cuda", dtype=torch.bfloat16)
    assert isinstance(model.embed.weight, FakeTensor) or isinstance(model.embed.weight.data, FakeTensor)
    assert model.lm_head.weight is model.embed.weight

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, 128, (2, 8), device="cuda:0")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids)
        loss = logits.float().mean()
    assert isinstance(loss, FakeTensor)
    assert loss.item() == 1.0
    assert torch.equal(logits, logits) is True

    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
"""
    )


def test_safetensors_header_only_fake_loader_and_staging_ring(tmp_path: Path) -> None:
    st_path = tmp_path / "model.safetensors"
    _run_py_isolated(
        f"""
import safetensors.torch as st_torch
import torch
from torch._subclasses.fake_tensor import FakeTensor
from ckpt_meta_sim.meta_operator import (
    _get_staging_tensor,
    install_meta_compute_hooks,
    meta_compute_context,
    pause_meta_modes,
)

install_meta_compute_hooks(world_size=1, local_rank=0, ring_mib=2, save_pattern="fast")
st_path = {str(st_path)!r}
with pause_meta_modes():
    ref = {{
        "w1": torch.arange(128, dtype=torch.float32).reshape(8, 16),
        "w2": torch.ones((4, 8), dtype=torch.bfloat16),
    }}
    st_torch.save_file(ref, st_path)

with meta_compute_context():
    loaded = st_torch.load_file(st_path, device="cpu")
    assert set(loaded.keys()) == {{"w1", "w2"}}
    assert isinstance(loaded["w1"], FakeTensor)
    assert tuple(loaded["w1"].shape) == (8, 16)
    assert loaded["w1"].dtype == torch.float32
    assert isinstance(loaded["w2"], FakeTensor)
    assert tuple(loaded["w2"].shape) == (4, 8)
    assert loaded["w2"].dtype == torch.bfloat16

real_loaded = st_torch.load_file(st_path, device="cpu")
assert not isinstance(real_loaded["w1"], FakeTensor)
assert torch.equal(real_loaded["w1"], ref["w1"])

buf_a = _get_staging_tensor((64, 64), torch.bfloat16)
buf_b = _get_staging_tensor((64, 64), torch.bfloat16)
assert buf_a.device.type == "cpu"
assert buf_a.shape == (64, 64)
assert buf_a.data_ptr() == buf_b.data_ptr()
assert buf_a.untyped_storage().nbytes() == 64 * 64 * 2
assert int(buf_a.view(torch.uint8).sum().item()) > 0
import io
b1, b2 = io.BytesIO(), io.BytesIO()
torch.save(buf_a, b1)
torch.save(torch.zeros((64, 64), dtype=torch.bfloat16), b2)
assert len(b1.getvalue()) == len(b2.getvalue())
"""
    )


def test_custom_meta_fake_op_registry() -> None:
    import metaops
    import ckpt_meta_sim.meta_operator as sim_meta_op

    # Verify ckpt-meta-sim delegates directly to the standalone metaops library.
    assert sim_meta_op.install_meta_compute_hooks is metaops.install_meta_compute_hooks
    assert sim_meta_op.meta_compute_context is metaops.meta_compute_context
    assert sim_meta_op.MetaOpsRuntime is metaops.MetaOpsRuntime
    assert sim_meta_op.MetaMFlashKVClient is metaops.MetaMFlashKVClient

    def _dummy_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    register_meta_fake_op("ckpt_meta_sim_test::noop", _dummy_fake)
    assert "ckpt_meta_sim_test::noop" in get_registered_meta_fake_ops()
    assert "ckpt_meta_sim_test::noop" in metaops.get_registered_meta_ops()


def test_native_fsdp_align_comparison_helpers(tmp_path: Path) -> None:
    gpu_ckpt = {
        "num_files": 3,
        "total_bytes": 1024,
        "files": {
            "model/__0_0.distcp": 500,
            "model/__1_0.distcp": 500,
            "model/.metadata": 24,
        },
    }
    meta_ckpt = {
        "num_files": 3,
        "total_bytes": 1025,
        "files": {
            "model/__0_0.distcp": 500,
            "model/__1_0.distcp": 500,
            "model/.metadata": 25,
        },
    }
    cmp_ckpt = compare_checkpoint_dirs(gpu_ckpt, meta_ckpt)
    assert cmp_ckpt["shard_bytes_exact_match"] is True
    assert cmp_ckpt["shard_diffs"] == {}
    assert cmp_ckpt["all_diffs"]["model/.metadata"]["diff"] == 1

    cw_gpu = tmp_path / "g.json"
    cw_meta = tmp_path / "m.json"
    sample_hits = {
        "hits": [
            {
                "count": 2,
                "frames": [
                    {"path": "/opt/miles/miles/a.py", "line": 10, "qualname": "run"},
                    {"path": "/opt/miles/miles/b.py", "line": 20, "qualname": "step"},
                ],
            }
        ]
    }
    cw_gpu.write_text(json.dumps(sample_hits), encoding="utf-8")
    cw_meta.write_text(json.dumps(sample_hits), encoding="utf-8")
    cmp_cw = compare_miles_callwatch(cw_gpu, cw_meta, miles_pkg_root="/opt/miles/miles")
    assert cmp_cw["all_stacks"]["shared_targets"] == 1
    assert cmp_cw["all_stacks"]["stack_jaccard"] == 1.0
    assert cmp_cw["runtime_only"]["shared_targets"] == 1


def test_multirank_fake_fsdp2_dcp_save_load_on_cpu(tmp_path: Path) -> None:
    """Spawn 2 CPU ranks under torchrun with FakeTensorMode + FakeProcessGroup + real DCP I/O."""
    script = tmp_path / "worker_fsdp2_dcp.py"
    ckpt_dir = tmp_path / "dcp_out"
    script.write_text(
        f"""
import os
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.device_mesh as dm
from torch.distributed.fsdp import fully_shard
from ckpt_meta_sim.meta_operator import install_meta_compute_hooks, meta_compute_context

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
install_meta_compute_hooks(world_size=world, local_rank=rank, ring_mib=4, save_pattern="zero")

with meta_compute_context():
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    mesh = dm.init_device_mesh("cuda", (world,), mesh_dim_names=("dp",))
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64, bias=False),
    ).to("cuda", dtype=torch.bfloat16)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    loss = model(x).float().mean()
    loss.backward()
    opt.step()

    state = {{"model": model.state_dict(), "opt": opt.state_dict()}}
    dcp.save(state, checkpoint_id={str(ckpt_dir)!r})
    dcp.load(state, checkpoint_id={str(ckpt_dir)!r})
    dist.barrier()
    dist.destroy_process_group()
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_COMPILE_DISABLE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(script),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (ckpt_dir / ".metadata").is_file()
    assert (ckpt_dir / "__0_0.distcp").is_file()
    assert (ckpt_dir / "__1_0.distcp").is_file()
    assert (ckpt_dir / "__0_0.distcp").stat().st_size > 0
    assert (ckpt_dir / "__1_0.distcp").stat().st_size > 0
