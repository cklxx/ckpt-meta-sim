"""Pure-CPU tests verifying meta-tensor storage simulation across GDCP and Native DCP."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ckpt_meta_sim.align import _detect_gdcp_root, compare_callwatch_files
from ckpt_meta_sim.cli import main as cli_main
from ckpt_meta_sim.meta_accessor import MetaStorageAccessor
from ckpt_meta_sim.models import PRESETS, estimate_logical_bytes, resolve_model_config
from ckpt_meta_sim.patterns import deterministic_bytes, deterministic_strided
from ckpt_meta_sim.runner import run_benchmark


def test_deterministic_strided_matches_byte_stream_aligned_and_unaligned():
    key = "layer.0.mlp.linear_fc1.weight"
    for base, width, counts, strides in (
        (0, 16, (4,), (32,)),
        (64, 24, (3, 2), (128, 32)),
        (5, 11, (3,), (17,)),
        (3, 7, (2, 3), (41, 13)),
    ):
        arr = deterministic_strided(key, base, width, counts, strides)
        assert arr.shape == (*counts, width)
        it = np.ndindex(*counts)
        for idx in it:
            off = base + sum(i * s for i, s in zip(idx, strides, strict=True))
            expected = deterministic_bytes(key, off, width)
            assert np.array_equal(arr[idx], expected)


def test_presets_and_logical_estimate():
    cfg = resolve_model_config("qwen3-4b")
    est = estimate_logical_bytes(cfg, "adamw-master")
    assert 7.5e9 < est["model_bytes"] < 8.5e9
    assert 50e9 < est["total_bytes"] < 62e9


@pytest.mark.parametrize("fmt", ["safetensors", "dcp", "hf"])
def test_gdcp_megatron_meta_swiglu_and_elastic_reshard(tmp_path, fmt):
    cfg = resolve_model_config("tiny", dtype="bf16")
    rep = run_benchmark(
        model_cfg=cfg,
        engine="gdcp-megatron",
        fmt=fmt,
        state="adamw-master",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={"world_size": 4, "tp": 2, "dp": 2, "pp": 1, "ep": 1},
        reshard={"world_size": 4, "tp": 1, "dp": 4, "pp": 1},
        target_root=tmp_path,
        ring_mib=2,
    )
    save, load, reshard = rep["phases"]
    if fmt == "hf":
        assert save["range_calls"] > 0
    else:
        assert save["strided_calls"] > 0
    assert load["byte_verified"] is True
    assert load["verified_bytes"] == load["moved_bytes"] > 0
    assert reshard["byte_verified"] is True
    assert reshard["verified_bytes"] == reshard["moved_bytes"] > 0


def test_gdcp_megatron_pp_and_moe_roundtrip(tmp_path):
    # Test PP=2 -> PP=1 reshard with dense SwiGLU meta weights + optimizer.
    cfg_pp = resolve_model_config("tiny", num_layers=4, tie_word_embeddings=True)
    rep_pp = run_benchmark(
        model_cfg=cfg_pp,
        engine="gdcp-megatron",
        fmt="safetensors",
        state="adamw-master",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={"world_size": 4, "tp": 2, "dp": 1, "pp": 2, "ep": 1},
        reshard={"world_size": 4, "tp": 1, "dp": 4, "pp": 1},
        target_root=tmp_path / "pp",
        ring_mib=2,
    )
    assert all(p["byte_verified"] for p in rep_pp["phases"][1:])

    # Test MoE (experts=4, ep=2, tp=2) meta roundtrip.
    cfg_moe = resolve_model_config("moe-mini", num_layers=2, num_experts=4)
    rep_moe = run_benchmark(
        model_cfg=cfg_moe,
        engine="gdcp-megatron",
        fmt="safetensors",
        state="adamw-master",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={"world_size": 4, "tp": 2, "dp": 2, "pp": 1, "ep": 2},
        target_root=tmp_path / "moe",
        ring_mib=2,
    )
    assert rep_moe["phases"][1]["byte_verified"] is True
    assert rep_moe["phases"][1]["verified_bytes"] > 0


@pytest.mark.parametrize("fmt", ["safetensors", "dcp"])
def test_gdcp_fsdp2_meta_roundtrip_and_reshard(tmp_path, fmt):
    cfg = resolve_model_config("tiny", dtype="bf16")
    rep = run_benchmark(
        model_cfg=cfg,
        engine="gdcp-fsdp2",
        fmt=fmt,
        state="adamw",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={
            "world_size": 4,
            "dp_replicate": 1,
            "dp_shard": 2,
            "tp": 2,
            "placement_policy": "default",
        },
        reshard={"world_size": 3, "dp_shard": 3, "tp": 1},
        target_root=tmp_path,
        ring_mib=2,
    )
    save, load, reshard = rep["phases"]
    if fmt == "hf":
        assert save["range_calls"] > 0
    else:
        assert save["strided_calls"] > 0
    assert load["byte_verified"] is True
    assert reshard["byte_verified"] is True


@pytest.mark.parametrize("layout_family", ["fsdp2", "megatron"])
def test_native_dcp_meta_roundtrip_and_reshard(tmp_path, layout_family):
    cfg = resolve_model_config("tiny", dtype="bf16")
    rep = run_benchmark(
        model_cfg=cfg,
        engine="native-dcp",
        fmt="dcp",
        state="adamw-master",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={
            "world_size": 4,
            "tp": 2,
            "dp": 2,
            "dp_shard": 2,
            "dp_replicate": 1,
            "pp": 1,
            "layout_family": layout_family,
        },
        reshard={"world_size": 2, "tp": 1, "dp": 2, "dp_shard": 2, "pp": 1},
        target_root=tmp_path,
        ring_mib=2,
    )
    _, load, reshard = rep["phases"]
    assert load["byte_verified"] is True and load["verified_bytes"] > 0
    assert reshard["byte_verified"] is True and reshard["verified_bytes"] > 0


def test_ring_stress_and_cli_matrix(tmp_path):
    rc = cli_main(
        [
            "matrix",
            "--target-root",
            str(tmp_path / "mat"),
            "--model",
            "tiny",
            "--tp",
            "2",
            "--dp",
            "2",
            "--sink",
            "ring",
            "--pattern",
            "fast",
            "--allow-divergent-replicas",
            "--compute-pause-ms",
            "0.5",
            "--ring-mib",
            "2",
            "--specs",
            "gdcp-megatron:safetensors,gdcp-fsdp2:dcp,native-dcp:dcp",
            "--out-json",
            str(tmp_path / "matrix.json"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "matrix.json").is_file()
    assert PRESETS["qwen3-4b"].hidden_size == 2560


def test_meta_accessor_cpu_scalar_strided_digest_and_pacing():
    from gdtensor.builder import Ok

    step = torch.tensor(7.0, dtype=torch.float32)
    meta_w = torch.empty((1024, 1024), dtype=torch.float32, device="meta")

    req = SimpleNamespace(
        tensors={"opt.step": step, "w": meta_w},
        ownership={"opt.step": ((0, 4),), "w": ((0, meta_w.numel() * 4),)},
        local_offset=lambda _k, off, _sz: off,
    )
    expected = step.numpy().tobytes()
    acc = MetaStorageAccessor(
        req, pattern="pos", sink="check", scalar_expected={"opt.step": expected}
    )
    out = bytearray(4)
    assert type(acc._read_strided_to_buffer("opt.step", 0, 4, (1,), (4,), out)) is Ok
    assert bytes(out) == expected
    assert acc.observed_scalars["opt.step"] == expected

    step.zero_()
    assert type(acc._write_strided_from_buffer("opt.step", 0, 4, (1,), (4,), out)) is Ok
    assert float(step.item()) == 7.0
    h_acc = hashlib.sha256()
    h_exp = hashlib.sha256()
    assert acc.packed_digest("opt.step", h_acc, 4) is True
    h_exp.update(expected)
    assert h_acc.digest() == h_exp.digest()

    bad = bytearray(b"\x00\x00\x00\x00")
    assert (
        type(acc._write_strided_from_buffer("opt.step", 0, 4, (1,), (4,), bad))
        is not Ok
    )

    paced = MetaStorageAccessor(
        req, pattern="fast", sink="ring", ring_bytes=4 << 20, accessor_gbps=0.2
    )
    chunks: list[int] = []

    def _cb(_ptr: int, sz: int):
        chunks.append(sz)
        return Ok(None)

    rng = SimpleNamespace(global_tensor_id="w", global_tensor_offset=0, size=4 << 20)
    assert type(paced.read_to_buffer(rng, _cb)) is Ok
    assert sum(chunks) == 4 << 20
    assert paced.accessor_seconds >= 0.015


def test_compare_callwatch_files_filters_compute_and_backend(tmp_path):
    gdcp_root = _detect_gdcp_root()
    core_file = str(gdcp_root / "gdcp" / "core.py")
    adapter_file = str(gdcp_root / "gdcp" / "adapters" / "torch_access.py")
    coord_file = str(gdcp_root / "gdtensor_conn" / "coord.py")

    def _hit(path: str, line: int, fn: str, count: int) -> dict:
        return {
            "count": count,
            "frames": [{"path": path, "line": line, "function": fn, "qualname": fn}],
        }

    gpu_doc = {
        "schema": "callwatch/1",
        "filter": "c_native",
        "stats": {"hits": 3},
        "hits": [
            _hit(core_file, 10, "transfer", 2),
            _hit(adapter_file, 20, "copy_cuda", 5),
            _hit(coord_file, 30, "nccl_wait", 1),
        ],
    }
    meta_doc = {
        "schema": "callwatch/1",
        "filter": "c_native",
        "stats": {"hits": 2},
        "hits": [
            _hit(core_file, 10, "transfer", 2),
            _hit(coord_file, 40, "gloo_wait", 1),
        ],
    }
    g_path = tmp_path / "gpu.json"
    m_path = tmp_path / "meta.json"
    g_path.write_text(json.dumps(gpu_doc))
    m_path.write_text(json.dumps(meta_doc))

    cmp = compare_callwatch_files(g_path, m_path, gdcp_root=gdcp_root)
    assert cmp["transfer_core"]["target_set_exact_match"] is True
    assert cmp["transfer_core"]["stack_set_exact_match"] is True
    assert cmp["transfer_core"]["target_count_mismatches"] == {}
    assert cmp["core"]["only_gpu_targets"] == ["gdtensor_conn/coord.py:nccl_wait"]
    assert cmp["all_gdcp"]["only_gpu_targets"] == [
        "gdcp/adapters/torch_access.py:copy_cuda",
        "gdtensor_conn/coord.py:nccl_wait",
    ]


def test_hf_config_loader_and_qwen3_miles_schema(tmp_path):
    from unittest.mock import patch

    from ckpt_meta_sim.megatron_builder import (
        MegatronParallelSpec,
        _padded_vocab,
        build_megatron_state,
    )
    from ckpt_meta_sim.models import model_config_from_hf

    qwen_dir = tmp_path / "custom_qwen3"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "tie_word_embeddings": True,
                "torch_dtype": "bfloat16",
            }
        )
    )
    parsed = model_config_from_hf(qwen_dir)
    qwen = PRESETS["qwen3-4b"]
    assert parsed.qk_layernorm is True
    assert parsed.tie_word_embeddings is True
    assert parsed.kv_channels == 128
    assert _padded_vocab(qwen, 2) == 152064
    assert _padded_vocab(qwen, 4) == 152064
    assert _padded_vocab(qwen, 8) == 152576

    tiny_q = resolve_model_config(
        "tiny", qk_layernorm=True, vocab_divisible_by=128, vocab_size=500
    )
    assert _padded_vocab(tiny_q, 2) == 512
    spec = MegatronParallelSpec(world_size=2, tp=2, dp=1, pp=1, ep=1)
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch(
            "torch.distributed.get_world_size",
            side_effect=lambda g=None: len(g) if isinstance(g, list) else 2,
        ),
        patch("torch.distributed.new_group", side_effect=lambda members, **kw: members),
    ):
        state, _ = build_megatron_state(
            tiny_q,
            spec,
            device="meta",
            state="adamw-master",
            loading=False,
            iteration=3,
        )
    ddp = state["model"][0]
    param_count = sum(1 for _ in ddp.module.parameters())
    # 2 layers * 8 params/layer + word_embeddings + final_layernorm = 18
    assert param_count == 2 * 8 + 2
    opt = state["optimizer"].chained_optimizers[0]
    assert len(opt.optimizer.param_groups) == 2
    assert {g["weight_decay"] for g in opt.optimizer.param_groups} == {0.0, 0.1}
    assert state["extra_state"]["iteration"] == 3
    assert state["extra_state"]["opt_param_scheduler"]["num_steps"] == 3

    moe_cfg_path = tmp_path / "moe.json"
    moe_cfg_path.write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "hidden_size": 512,
                "num_hidden_layers": 2,
                "intermediate_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 64,
                "vocab_size": 1024,
                "num_experts": 8,
                "moe_intermediate_size": 384,
            }
        )
    )
    moe = resolve_model_config(str(moe_cfg_path))
    assert moe.num_experts == 8
    assert moe.moe_ffn_hidden_size == 384


def test_arbitrary_text_tokenizer_and_cpu_grpo_rollout(tmp_path):
    from ckpt_meta_sim.miles_data import (
        CpuRolloutManager,
        estimate_rl_step_timing,
        load_cpu_tokenizer,
        load_prompts,
    )

    prompts_file = tmp_path / "custom_prompts.jsonl"
    prompts_file.write_text(
        json.dumps(
            {"prompt": [{"role": "user", "content": "Solve 6*7"}], "label": "42"}
        )
        + "\n"
        + json.dumps({"text": "Explain distributed checkpoint resharding cleanly."})
        + "\n"
    )
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "vocab": {
                        "<|im_start|>": 1,
                        "<|im_end|>": 2,
                        "Solve": 10,
                        "Ġ6*7": 11,
                        "Explain": 12,
                    }
                },
                "added_tokens": [{"id": 15, "content": "user"}],
            }
        )
    )
    tok = load_cpu_tokenizer(tok_dir, vocab_size=512)
    records = load_prompts(
        prompts_file, inline_prompts=["Direct CLI inline prompt"], shuffle=False
    )
    assert len(records) == 3

    for mode in ("inproc", "http"):
        mgr = CpuRolloutManager(
            tokenizer=tok,
            prompts=records,
            rollout_batch_size=3,
            n_samples_per_prompt=4,
            max_prompt_len=128,
            max_response_len=24,
            micro_batch_size=2,
            rm_type="math",
            rollout_mode=mode,
        )
        batch = mgr.generate_step(rollout_id=1)
        assert batch["num_prompts"] == 3
        assert batch["num_samples"] == 12
        assert batch["total_tokens"] > 12
        assert batch["num_microbatches"] == 6
        assert batch["advantage_abs_mean"] > 0.0

    timing = estimate_rl_step_timing(
        PRESETS["qwen3-4b"],
        world_size=4,
        tp=2,
        dp=2,
        pp=1,
        total_tokens=2048,
        response_tokens=1024,
        num_samples=16,
    )
    assert (
        timing["rollout_s"] > 0
        and timing["train_s"] > 0
        and timing["update_weights_s"] > 0
    )


def test_run_rl_simulation_and_compare_real(tmp_path):
    from ckpt_meta_sim.align import compare_real_rl_trace
    from ckpt_meta_sim.cli import main_rl
    from ckpt_meta_sim.runner import run_rl_simulation

    prompt_txt = tmp_path / "prompts.txt"
    prompt_txt.write_text("First custom RL prompt\nSecond custom RL prompt\n")

    rl_rep = run_rl_simulation(
        model_cfg=resolve_model_config("tiny", qk_layernorm=True),
        engine="gdcp-megatron",
        fmt="safetensors",
        state="adamw-master",
        device="meta",
        sink="check",
        pattern="pos",
        parallel={"world_size": 4, "tp": 2, "dp": 2, "pp": 1, "ep": 1},
        reshard={"world_size": 4, "tp": 1, "dp": 4, "pp": 1},
        target_root=tmp_path / "rl_work",
        cold_load_model=True,
        rl_steps=2,
        save_interval=1,
        post_reshard_steps=1,
        prompt_data=prompt_txt,
        rm_type="length",
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        max_response_len=16,
        ring_mib=2,
    )
    phase_names = [p["phase"] for p in rl_rep["phases"]]
    assert phase_names == [
        "cold_load_model",
        "save_step_1",
        "save_step_2",
        "reshard_resume_load",
        "post_reshard_save_step_3",
    ]
    by_phase = {p["phase"]: p for p in rl_rep["phases"]}
    assert by_phase["cold_load_model"]["byte_verified"] is True
    assert by_phase["reshard_resume_load"]["byte_verified"] is True
    for save_name in ("save_step_1", "save_step_2", "post_reshard_save_step_3"):
        assert by_phase[save_name]["file_io"]["pwrite_bytes"] > 0
        assert by_phase[save_name]["disk_bytes"] > 0
    resume_ph = by_phase["reshard_resume_load"]
    assert resume_ph["loaded_iteration"] == 2

    # Fixture check for compare-real against synthetic Real Miles trace dir.
    trace_dir = tmp_path / "real_traces"
    trace_dir.mkdir()
    save1 = next(p for p in rl_rep["phases"] if p["phase"] == "save_step_1")
    cold = next(p for p in rl_rep["phases"] if p["phase"] == "cold_load_model")
    for fname, src in (
        ("perf_tp2dp2_load_opt0.json", cold),
        ("perf_tp2dp2_save_iter1.json", save1),
        ("perf_tp4dp1_reshard_load_opt1.json", resume_ph),
    ):
        (trace_dir / fname).write_text(
            json.dumps(
                {
                    "wall_s": src["wall_s"],
                    "barrier_wall_s": src["wall_s"],
                    "disk_files": src["disk_files"],
                    "disk_bytes": src["disk_bytes"],
                    "file_io": src["file_io"],
                    "strided_calls": src["strided_calls"],
                    "range_calls": src["range_calls"],
                    "stages_max_s": src["stages_max_s"],
                }
            )
        )
    cmp = compare_real_rl_trace(real_trace_dir=trace_dir, sim_report=rl_rep)
    assert cmp["phases_compared"] == 3
    assert cmp["all_file_io_exact"] is True
    assert cmp["all_disk_bytes_exact"] is True
    assert cmp["all_strided_exact"] is True

    out_rl_json = tmp_path / "cli_rl.json"
    rc = main_rl(
        [
            "--target-root",
            str(tmp_path / "cli_rl_tmp"),
            "--model",
            "tiny",
            "--tp",
            "2",
            "--dp",
            "1",
            "--rl-steps",
            "1",
            "--prompt",
            "Inline prompt check",
            "--no-sleep",
            "--out-json",
            str(out_rl_json),
        ]
    )
    assert rc == 0
    assert out_rl_json.is_file()

    out_cmp_json = tmp_path / "cli_cmp.json"
    rc_cmp = cli_main(
        [
            "compare-real",
            "--real-trace-dir",
            str(trace_dir),
            "--sim-json",
            str(out_rl_json),
            "--out-json",
            str(out_cmp_json),
        ]
    )
    assert rc_cmp == 0
    assert out_cmp_json.is_file()
