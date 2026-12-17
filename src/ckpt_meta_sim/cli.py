"""CLI entry point (`ckpt-sim`) for CPU meta-tensor checkpoint storage stress testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .align import compare_real_rl_trace, run_alignment
from .miles_integration.miles_full_runner import run_miles_full_simulation
from .miles_integration.native_fsdp_align import run_native_miles_fsdp_alignment
from .models import PRESETS, estimate_logical_bytes, resolve_model_config
from .runner import run_benchmark, run_rl_simulation


def _parse_parallel(a) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if a.engine == "gdcp-megatron" or (
        a.engine == "native-dcp" and a.layout_family == "megatron"
    ):
        tp = a.tp
        pp = a.pp
        ep = a.ep
        if a.ranks is not None and a.dp is None:
            if a.ranks % (tp * pp) != 0:
                raise ValueError(f"ranks({a.ranks}) not divisible by tp({tp})*pp({pp})")
            dp = a.ranks // (tp * pp)
        else:
            dp = a.dp if a.dp is not None else max(1, (a.ranks or 2) // (tp * pp))
        world = a.ranks if a.ranks is not None else tp * dp * pp
        par: dict[str, Any] = {
            "world_size": world,
            "tp": tp,
            "dp": dp,
            "pp": pp,
            "ep": ep,
            "layout_family": "megatron",
        }
    else:
        tp = a.tp
        dp_rep = a.dp_replicate
        if a.ranks is not None and a.dp is None:
            if a.ranks % (tp * dp_rep) != 0:
                raise ValueError(
                    f"ranks({a.ranks}) not divisible by tp({tp})*dp_replicate({dp_rep})"
                )
            dp_shard = a.ranks // (tp * dp_rep)
        else:
            dp_shard = (
                a.dp if a.dp is not None else max(1, (a.ranks or 2) // (tp * dp_rep))
            )
        world = a.ranks if a.ranks is not None else dp_rep * dp_shard * tp
        par = {
            "world_size": world,
            "dp_replicate": dp_rep,
            "dp_shard": dp_shard,
            "tp": tp,
            "placement_policy": a.placement_policy,
            "layout_family": "fsdp2",
        }

    reshard = None
    if any(
        v is not None
        for v in (a.reshard_ranks, a.reshard_tp, a.reshard_dp, a.reshard_pp)
    ):
        rtp = a.reshard_tp if a.reshard_tp is not None else par.get("tp", 1)
        rpp = a.reshard_pp if a.reshard_pp is not None else par.get("pp", 1)
        if par.get("layout_family") == "megatron":
            if a.reshard_ranks is not None and a.reshard_dp is None:
                rdp = a.reshard_ranks // (rtp * rpp)
            else:
                rdp = a.reshard_dp if a.reshard_dp is not None else par.get("dp", 1)
            rworld = a.reshard_ranks if a.reshard_ranks is not None else rtp * rdp * rpp
            reshard = {"world_size": rworld, "tp": rtp, "dp": rdp, "pp": rpp}
        else:
            rdp_rep = par.get("dp_replicate", 1)
            if a.reshard_ranks is not None and a.reshard_dp is None:
                rdp_shard = a.reshard_ranks // (rtp * rdp_rep)
            else:
                rdp_shard = (
                    a.reshard_dp if a.reshard_dp is not None else par.get("dp_shard", 1)
                )
            rworld = (
                a.reshard_ranks
                if a.reshard_ranks is not None
                else rdp_rep * rdp_shard * rtp
            )
            reshard = {"world_size": rworld, "tp": rtp, "dp_shard": rdp_shard}
    return par, reshard


def _print_summary(report: dict[str, Any]) -> None:
    est = report["logical_estimate"]
    print(
        f"\n[ckpt-sim] model={report['model']} engine={report['engine']} fmt={report['format']} "
        f"device={report['device']} sink={report['sink']} pattern={report['pattern']} "
        f"logical={est['total_bytes'] / 1e9:.3f} GB (model={est['model_bytes'] / 1e9:.3f} GB, "
        f"opt={est['optimizer_bytes'] / 1e9:.3f} GB)"
    )
    print(
        f"{'Phase':14s} {'Ranks':>5s} {'Wall':>8s} {'Data':>9s} {'Rate':>10s} "
        f"{'Files':>5s} {'Strided':>8s} {'Range':>8s} {'RSS/rank':>10s} {'Verified':>8s}"
    )
    for ph in report["phases"]:
        print(
            f"{ph['phase']:14s} {ph['ranks']:5d} {ph['wall_s']:7.3f}s "
            f"{ph['moved_bytes'] / 1e9:8.3f}G {ph['throughput_gb_s']:7.3f} GB/s "
            f"{ph['disk_files']:5d} {ph['strided_calls']:8d} {ph['range_calls']:8d} "
            f"{ph['peak_rss_per_rank_mib']:7.1f} MiB {ph['byte_verified']!s:>8s}"
        )
        stages = " ".join(
            f"{k}={v:.3f}s" for k, v in ph["stages_max_s"].items() if v >= 0.001
        )
        io = ph["file_io"]
        print(
            f"  stages: {stages or '(none)'} | FileIO pread={io['pread_ops']} "
            f"({io['pread_bytes'] / 1e6:.1f} MB) pwrite={io['pwrite_ops']} ({io['pwrite_bytes'] / 1e6:.1f} MB)"
        )


def _print_rl_summary(report: dict[str, Any]) -> None:
    _print_summary(report)
    print(
        f"  [miles-rl] tokenizer={report['tokenizer_backend']} prompts={report['prompt_count']} "
        f"rollout={report['rollout_mode']} rm={report['rm_type']} adv={report['advantage_estimator']} "
        f"total_wall={report['total_wall_s']:.3f}s storage={report['total_storage_wall_s']:.3f}s "
        f"compute_sim={report['total_compute_sim_s']:.3f}s storage_frac={report['storage_fraction']:.1%}"
    )
    for ev in report["steps"]:
        if ev["event"] == "rl_step":
            print(
                f"    step={ev['step']:2d} ({ev['stage']:12s}) tokens={ev['total_tokens']:5d} "
                f"rew={ev['reward_mean']:.3f}±{ev['reward_std']:.3f} adv_abs={ev['advantage_abs_mean']:.3f} "
                f"rollout={ev['rollout_sim_s']:.2f}s train={ev['train_sim_s']:.2f}s "
                f"uw={ev['update_weights_sim_s']:.2f}s save={ev['save_phase']}({ev['save_wall_s']:.3f}s)"
            )
        else:
            print(
                f"    event={ev['event']:20s} stage={ev['stage']} wall={ev['storage_wall_s']:.3f}s "
                f"verified={ev['byte_verified']} iter={ev.get('loaded_iteration', '-')}"
            )


def _print_real_comparison(rep: dict[str, Any]) -> None:
    print(
        f"\n[ckpt-sim compare-real] model={rep['model']} engine={rep['engine']} fmt={rep['format']} "
        f"phases={rep['phases_compared']} file_io_exact={rep['all_file_io_exact']} "
        f"disk_exact={rep['all_disk_bytes_exact']} strided_exact={rep['all_strided_exact']}"
    )
    for item in rep["perf_comparison"]:
        print(
            f"  {item['phase']:22s} Real={item['gpu_wall_s']:6.3f}s Meta={item['meta_wall_s']:6.3f}s "
            f"ratio={item['wall_ratio_meta_over_gpu']:.3f}x "
            f"io_exact={item['file_io_exact_match']} disk_diff={item['disk_bytes_diff']}B "
            f"files=({item['gpu_disk_files']},{item['meta_disk_files']}) "
            f"strided=({item['gpu_strided_calls']},{item['meta_strided_calls']})"
        )
        for st_name, st_vals in item["stages"].items():
            if st_vals["gpu_s"] >= 0.001 or st_vals["meta_s"] >= 0.001:
                print(
                    f"    stage {st_name:16s}: real={st_vals['gpu_s']:.4f}s meta={st_vals['meta_s']:.4f}s"
                )
    for pname, pcmp in rep.get("callwatch_comparison", {}).items():
        tc = pcmp["transfer_core"]
        core = pcmp["core"]
        print(
            f"  [callwatch {pname}] filter=({pcmp['filter_gpu']},{pcmp['filter_meta']}) "
            f"transfer_core={tc['shared_targets']}/{tc['gpu_targets']} "
            f"tc_target_exact={tc['target_set_exact_match']} tc_stack_exact={tc['stack_set_exact_match']} "
            f"tc_count_diffs={len(tc['target_count_mismatches'])} "
            f"core={core['shared_targets']}/{core['gpu_targets']} "
            f"tc_only_real={tc['only_gpu_targets']} tc_only_meta={tc['only_meta_targets']}"
        )


def _add_common_args(
    p: argparse.ArgumentParser, *, require_target_root: bool = True
) -> None:
    p.add_argument(
        "--target-root",
        type=Path,
        required=require_target_root,
        default=None if require_target_root else Path("tmp-miles-rl"),
    )
    p.add_argument(
        "--model",
        default="tiny",
        help=f"Model preset {sorted(PRESETS)} OR local HuggingFace model dir / config.json",
    )
    p.add_argument(
        "--hf-config",
        type=Path,
        default=None,
        help="Path to HuggingFace config.json or model directory",
    )
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--ffn", type=int, default=None)
    p.add_argument("--vocab", type=int, default=None)
    p.add_argument("--experts", type=int, default=None)
    p.add_argument("--dtype", default=None, choices=["bf16", "fp16", "fp32"])
    p.add_argument(
        "--qk-layernorm",
        dest="qk_layernorm",
        action="store_true",
        default=None,
    )
    p.add_argument(
        "--no-qk-layernorm",
        dest="qk_layernorm",
        action="store_false",
    )
    p.add_argument("--vocab-divisible-by", type=int, default=None)
    p.add_argument(
        "--state",
        default="adamw-master",
        choices=["model", "adamw", "adamw-master", "flat", "sgd"],
    )
    p.add_argument("--device", default="meta", choices=["meta", "cpu", "cuda"])
    p.add_argument("--sink", default="check", choices=["check", "ring"])
    p.add_argument("--pattern", default="pos", choices=["pos", "fast", "zero"])
    p.add_argument("--ranks", type=int, default=None)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dp", type=int, default=None)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--dp-replicate", type=int, default=1)
    p.add_argument(
        "--placement-policy",
        default="default",
        choices=["default", "shard1", "mixed-o-proj"],
    )
    p.add_argument("--layout-family", default="fsdp2", choices=["fsdp2", "megatron"])
    p.add_argument("--reshard-ranks", type=int, default=None)
    p.add_argument("--reshard-tp", type=int, default=None)
    p.add_argument("--reshard-dp", type=int, default=None)
    p.add_argument("--reshard-pp", type=int, default=None)
    p.add_argument("--ring-mib", type=int, default=16)
    p.add_argument("--trace-io", action="store_true")
    p.add_argument("--allow-divergent-replicas", action="store_true")
    p.add_argument("--compute-pause-ms", type=float, default=0.0)
    p.add_argument("--native-fsync", action="store_true")
    p.add_argument("--native-threads", type=int, default=1)
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--no-instrument", action="store_true")
    p.add_argument(
        "--accessor-gbps",
        type=float,
        default=0.0,
        help="Target per-rank Meta accessor staging+comm bandwidth in GB/s (1e9 B/s; 0=unpaced)",
    )
    p.add_argument("--out-json", type=Path, default=None)


def _add_rl_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--engine",
        default="gdcp-megatron",
        choices=["gdcp-megatron", "gdcp-fsdp2", "native-dcp"],
    )
    p.add_argument(
        "--format", default="safetensors", choices=["safetensors", "dcp", "hf"]
    )
    p.add_argument("--prompt-data", type=Path, default=None)
    p.add_argument("--prompt", action="append", default=None)
    p.add_argument("--input-key", default="prompt")
    p.add_argument("--label-key", default="label")
    p.add_argument("--tokenizer", type=Path, default=None)
    p.add_argument(
        "--apply-chat-template",
        dest="apply_chat_template",
        action="store_true",
        default=True,
    )
    p.add_argument(
        "--no-chat-template",
        dest="apply_chat_template",
        action="store_false",
    )
    p.add_argument("--rollout-shuffle", action="store_true")
    p.add_argument("--rollout-batch-size", type=int, default=4)
    p.add_argument("--n-samples-per-prompt", type=int, default=4)
    p.add_argument("--rollout-max-prompt-len", type=int, default=1024)
    p.add_argument("--rollout-max-response-len", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument(
        "--rm-type",
        default="math",
        choices=["math", "length", "echo", "auto"],
    )
    p.add_argument(
        "--advantage-estimator",
        default="grpo",
        choices=["grpo", "reinforce_plus_plus"],
    )
    p.add_argument("--rollout-mode", default="inproc", choices=["inproc", "http"])
    p.add_argument("--rl-steps", type=int, default=2)
    p.add_argument("--save-interval", type=int, default=1)
    p.add_argument("--post-reshard-steps", type=int, default=1)
    p.add_argument("--global-steps", type=int, default=1)
    p.add_argument("--cold-ckpt", type=Path, default=None)
    p.add_argument("--no-cold-load", action="store_true")
    p.add_argument("--rollout-s", type=float, default=None)
    p.add_argument("--train-s", type=float, default=None)
    p.add_argument("--update-weights-s", type=float, default=None)
    p.add_argument("--auto-timing", action="store_true")
    p.add_argument("--gpu-tflops", type=float, default=148.0)
    p.add_argument("--link-gbps", type=float, default=12.0)
    p.add_argument("--no-sleep", action="store_true")
    p.add_argument("--callwatch-dir", type=Path, default=None)


def _add_miles_full_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--engine",
        default="gdcp-megatron",
        choices=["gdcp-megatron", "gdcp-fsdp2", "native-dcp"],
    )
    p.add_argument(
        "--format", default="safetensors", choices=["safetensors", "dcp", "hf"]
    )
    p.add_argument("--hf-checkpoint", type=Path, default=None)
    p.add_argument("--miles-root", type=Path, default=None)
    p.add_argument("--prompt-data", type=Path, default=None)
    p.add_argument("--num-rollout", type=int, default=2)
    p.add_argument("--save-interval", type=int, default=1)
    p.add_argument("--keep-recent-checkpoints", type=int, default=None)
    p.add_argument("--keep-checkpoint-every", type=int, default=None)
    p.add_argument("--rollout-batch-size", type=int, default=2)
    p.add_argument("--n-samples-per-prompt", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--rollout-max-prompt-len", type=int, default=1024)
    p.add_argument("--rollout-max-response-len", type=int, default=128)
    p.add_argument("--num-rollout-engines", type=int, default=1)
    p.add_argument(
        "--kv-backend",
        default="posix",
        choices=["posix", "memory", "eic", "hicache", "mooncake"],
    )
    p.add_argument("--kv-fsync", action="store_true")
    p.add_argument("--kv-block-size", type=int, default=64)
    p.add_argument("--kv-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--kv-page-bytes", type=int, default=None)
    p.add_argument("--kv-l1-pages", type=int, default=64)
    p.add_argument("--kv-l2-pages", type=int, default=256)
    p.add_argument("--kv-batch-pages", type=int, default=32)
    p.add_argument("--kv-verify-bytes", action="store_true")
    p.add_argument(
        "--kv-invalidation-mode",
        default="namespace",
        choices=["namespace", "flush", "none"],
    )
    p.add_argument(
        "--no-kv-write-through",
        dest="kv_write_through",
        action="store_false",
        default=True,
    )
    p.add_argument(
        "--no-query-cache",
        dest="query_cache_enabled",
        action="store_false",
        default=True,
    )
    p.add_argument("--agentx-max-traces", type=int, default=None)
    p.add_argument("--agentx-max-turns", type=int, default=None)
    p.add_argument("--eic-instance-id", default="default")
    p.add_argument("--eic-endpoint", default="127.0.0.1:8080")
    p.add_argument("--eic-namespace", default="")
    p.add_argument("--eic-flag-file", default="")
    p.add_argument("--mooncake-master", default="127.0.0.1:50051")
    p.add_argument("--cold-seed", action="store_true")
    p.add_argument(
        "--auto-timing",
        dest="auto_timing",
        action="store_true",
        default=True,
    )
    p.add_argument("--no-auto-timing", dest="auto_timing", action="store_false")
    p.add_argument("--simulate-sleep", action="store_true")
    p.add_argument(
        "--no-namespaced-radix-cache",
        dest="namespaced_radix_cache",
        action="store_false",
        default=True,
    )
    p.add_argument(
        "--trainer-mode",
        default="meta-sim",
        choices=["meta-sim", "native-meta-op"],
        help="Trainer execution mode: lightweight MetaTrainRayActor or unmodified Miles FSDPTrainRayActor under FakeTensorMode",
    )
    p.add_argument("--ray-cpus", type=int, default=None)
    p.add_argument("--timeout-s", type=float, default=600.0)


def _print_miles_full_summary(rep: dict[str, Any]) -> None:
    par = rep["parallel"]
    dl = rep.get("dataloader", {})
    kvq = rep.get("kv_and_query_cache", {})
    qc = kvq.get("query_cache", {})
    l3 = kvq.get("kv_l3_io") or kvq.get("storage_totals", {})
    kvc = kvq.get("kv_cache", {})
    ckpt = rep.get("checkpoint", {})
    print(
        f"[miles-full {rep['engine']}/{rep['format']} {rep['model']} kv={rep['kv_backend']}] "
        f"world={par['world_size']}(TP={par['tp']},DP={par['dp']},PP={par['pp']}) "
        f"rollouts={rep['num_rollout']} wall={rep['driver_wall_s']:.2f}s"
    )
    print(
        f"  dataloader: read_ops={dl.get('data_read_ops', 0)} bytes={dl.get('data_read_bytes', 0)} "
        f"batches={dl.get('batches_served', 0)} samples={dl.get('samples_served', 0)} "
        f"ckpt_saves={dl.get('checkpoint_saves', 0)} save_bytes={dl.get('checkpoint_save_bytes', 0)}"
    )
    print(
        f"  query_cache: queries={qc.get('queries', 0)} hits={qc.get('hits', 0)} "
        f"misses={qc.get('misses', 0)} writes={qc.get('writes', 0)} "
        f"bytes(hit/write)={qc.get('hit_bytes', 0)}/{qc.get('write_bytes', 0)}"
    )
    print(
        f"  kv_l3({rep['kv_backend']}): turns={kvc.get('turns', 0)} "
        f"hits(L1/L2/L3/miss)={kvc.get('l1_hits', 0)}/{kvc.get('l2_hits', 0)}/{kvc.get('l3_hits', 0)}/{kvc.get('misses', 0)} "
        f"set={l3.get('set_keys', 0)} ({l3.get('set_bytes', 0) / 1e6:.2f}MB) "
        f"get={l3.get('get_keys', 0)} ({l3.get('get_bytes', 0) / 1e6:.2f}MB) "
        f"exist_calls={l3.get('exists_calls', 0)}"
    )
    for ph in ckpt.get("phases", []):
        fio = ph.get("file_io", {})
        print(
            f"  ckpt {ph['phase']}: wall={ph['wall_s']:.4f}s "
            f"bytes={ph['moved_bytes'] / 1e6:.2f}MB files={ph.get('disk_files', 0)} "
            f"strided={ph.get('strided_calls', 0)} range={ph.get('range_calls', 0)} "
            f"pwrite={fio.get('pwrite_ops', 0)} pread={fio.get('pread_ops', 0)} "
            f"verified={ph.get('byte_verified', False)}"
        )
    if ckpt.get("reshard_verification"):
        rs = ckpt["reshard_verification"]
        rpar = rs["parallel"]
        print(
            f"  reshard({rpar['world_size']}r TP={rpar['tp']},DP={rpar['dp']}): "
            f"step={rs['target_step']} wall={rs['wall_s']:.4f}s "
            f"bytes={rs['moved_bytes'] / 1e6:.2f}MB verified={rs['byte_verified']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ckpt-sim")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser(
        "run", help="Run save/load/(reshard) benchmark cleanly on CPU"
    )
    p_run.add_argument(
        "--engine",
        default="gdcp-megatron",
        choices=["gdcp-megatron", "gdcp-fsdp2", "native-dcp"],
    )
    p_run.add_argument(
        "--format", default="safetensors", choices=["safetensors", "dcp", "hf"]
    )
    _add_common_args(p_run)

    p_mat = sub.add_parser("matrix", help="Run multiple engines/formats side by side")
    p_mat.add_argument(
        "--specs",
        default="gdcp-megatron:safetensors,gdcp-megatron:dcp,gdcp-fsdp2:safetensors,native-dcp:dcp",
    )
    _add_common_args(p_mat)
    p_mat.set_defaults(engine="gdcp-megatron")

    p_pre = sub.add_parser(
        "presets", help="List built-in model presets & checkpoint byte sizes"
    )
    p_pre.add_argument(
        "--state",
        default="adamw-master",
        choices=["model", "adamw", "adamw-master", "flat", "sgd"],
    )

    p_align = sub.add_parser(
        "align",
        help="Compare real GPU (cuda/nccl) vs Meta simulator (API callwatch + Stage/FileIO time)",
    )
    p_align.add_argument(
        "--engine",
        default="gdcp-megatron",
        choices=["gdcp-megatron", "gdcp-fsdp2", "native-dcp"],
    )
    p_align.add_argument(
        "--format", default="safetensors", choices=["safetensors", "dcp", "hf"]
    )
    p_align.add_argument("--no-callwatch", action="store_true")
    _add_common_args(p_align)
    p_align.set_defaults(sink="ring", pattern="fast")

    p_rl = sub.add_parser(
        "rl",
        help="Run full Miles RL lifecycle on CPU/Meta with any HF model & any prompt text",
    )
    _add_common_args(p_rl, require_target_root=False)
    _add_rl_args(p_rl)

    p_creal = sub.add_parser(
        "compare-real",
        help="Compare Real Miles RL perf/callwatch trace JSON against Meta simulator",
    )
    p_creal.add_argument("--real-trace-dir", type=Path, required=True)
    p_creal.add_argument("--sim-json", type=Path, default=None)
    p_creal.add_argument("--cw-meta-dir", type=Path, default=None)
    _add_common_args(p_creal, require_target_root=False)
    _add_rl_args(p_creal)

    p_mf = sub.add_parser(
        "miles-full",
        help="Run FULL real Miles framework pipeline (Ray + MilesRouter + AgentX + KV/QueryCache + GDCP)",
    )
    _add_common_args(p_mf, require_target_root=False)
    _add_miles_full_args(p_mf)
    p_mf.set_defaults(sink="ring", pattern="fast")

    p_am = sub.add_parser(
        "align-miles",
        help="Compare unmodified Miles FSDPTrainRayActor on GPU vs CPU Meta-operator (FakeTensorMode) with callwatch",
    )
    p_am.add_argument("--hf-checkpoint", type=Path, required=True)
    p_am.add_argument("--target-root", type=Path, default=Path("tmp-align-miles"))
    p_am.add_argument("--prompt-data", type=Path, default=None)
    p_am.add_argument("--world-size", type=int, default=2)
    p_am.add_argument("--mode", default="both", choices=["both", "gpu", "meta"])
    p_am.add_argument("--keep-fp32-master", action="store_true", default=False)
    p_am.add_argument("--ring-mib", type=int, default=16)
    p_am.add_argument("--save-pattern", default="zero", choices=["zero", "fast"])
    p_am.add_argument("--no-callwatch", action="store_true")
    p_am.add_argument("--miles-pkg-root", type=Path, default=None)
    p_am.add_argument("--timeout-s", type=float, default=1800.0)
    p_am.add_argument("--out-json", type=Path, default=None)

    a = parser.parse_args(argv)
    if a.cmd == "presets":
        for name, cfg in PRESETS.items():
            est = estimate_logical_bytes(cfg, a.state)
            print(
                f"{name:12s} L={cfg.num_layers:2d} H={cfg.hidden_size:4d} F={cfg.ffn_hidden_size:5d} "
                f"E={cfg.num_experts:3d} total({a.state})={est['total_bytes'] / 1e9:7.2f} GB "
                f"(model={est['model_bytes'] / 1e9:5.2f} GB)"
            )
        return 0

    if a.cmd == "align-miles":
        rep = run_native_miles_fsdp_alignment(
            hf_checkpoint=a.hf_checkpoint,
            target_root=a.target_root,
            prompt_data=a.prompt_data,
            world_size=a.world_size,
            mode=a.mode,
            keep_fp32_master=a.keep_fp32_master,
            ring_mib=a.ring_mib,
            save_pattern=a.save_pattern,
            with_callwatch=not a.no_callwatch,
            miles_pkg_root=a.miles_pkg_root,
            timeout_s=a.timeout_s,
        )
        print(
            f"\n[ckpt-sim align-miles] mode={rep['mode']} world={rep['world_size']} "
            f"hf={rep['hf_checkpoint']} ring_mib={rep['ring_mib']}"
        )
        for m, info in rep["runs"].items():
            print(
                f"  [{m}] outcome={info['outcome']} rss={info['peak_rss_mib']}MiB "
                f"gpu={info['gpu_peak_mib']}MiB synced={info['synced_tensors']}({info['num_weight_buckets']}b) "
                f"timings={info['timings']} files={info['checkpoint']['num_files']} bytes={info['checkpoint']['total_bytes']}"
            )
        if "checkpoint_comparison" in rep:
            cc = rep["checkpoint_comparison"]
            print(
                f"  [ckpt diff] shard_exact={cc['shard_bytes_exact_match']} "
                f"gpu={cc['gpu_total_bytes']}B meta={cc['meta_total_bytes']}B all_diffs={cc['all_diffs']}"
            )
        for rk, cw in rep.get("callwatch_comparison", {}).items():
            a_st = cw["all_stacks"]
            r_st = cw["runtime_only"]
            print(
                f"  [callwatch {rk}] all={a_st['shared_targets']}/{a_st['gpu_targets']} "
                f"(jaccard={a_st['stack_jaccard']}, cnt_diff={len(a_st['target_count_mismatches'])}) "
                f"rt={r_st['shared_targets']}/{r_st['gpu_targets']} "
                f"(jaccard={r_st['stack_jaccard']}, cnt_diff={len(r_st['target_count_mismatches'])})"
            )
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if a.cmd == "compare-real" and a.sim_json is not None:
        sim_rep = json.loads(a.sim_json.read_text(encoding="utf-8"))
        rep = compare_real_rl_trace(
            real_trace_dir=a.real_trace_dir,
            sim_report=sim_rep,
            cw_meta_dir=a.cw_meta_dir or a.callwatch_dir,
        )
        _print_real_comparison(rep)
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(rep, indent=2))
        return 0

    model_cfg = resolve_model_config(
        a.model,
        hf_config=getattr(a, "hf_checkpoint", None) or a.hf_config,
        num_layers=a.layers,
        hidden_size=a.hidden,
        ffn_hidden_size=a.ffn,
        vocab_size=a.vocab,
        num_experts=a.experts,
        dtype=a.dtype,
        qk_layernorm=a.qk_layernorm,
        vocab_divisible_by=a.vocab_divisible_by,
    )

    if a.cmd == "miles-full":
        par, reshard = _parse_parallel(a)
        fmt = "dcp" if a.engine == "native-dcp" else a.format
        hf_ckpt = a.hf_checkpoint or a.hf_config or (Path(a.model) if Path(a.model).is_dir() else None)
        rep = run_miles_full_simulation(
            target_root=a.target_root,
            model=model_cfg,
            hf_checkpoint=hf_ckpt,
            miles_root=a.miles_root,
            prompt_data=a.prompt_data,
            engine=a.engine,
            fmt=fmt,
            state=a.state,
            tp=int(par.get("tp", a.tp)),
            dp=int(par.get("dp", par.get("dp_shard", 1) * par.get("dp_replicate", 1))),
            pp=int(par.get("pp", a.pp)),
            ep=int(par.get("ep", a.ep)),
            sink=a.sink,
            pattern=a.pattern,
            ring_mib=a.ring_mib,
            accessor_gbps=a.accessor_gbps,
            num_rollout=a.num_rollout,
            save_interval=a.save_interval,
            keep_recent_checkpoints=a.keep_recent_checkpoints,
            keep_checkpoint_every=a.keep_checkpoint_every,
            rollout_batch_size=a.rollout_batch_size,
            n_samples_per_prompt=a.n_samples_per_prompt,
            micro_batch_size=a.micro_batch_size,
            rollout_max_prompt_len=a.rollout_max_prompt_len,
            rollout_max_response_len=a.rollout_max_response_len,
            num_rollout_engines=a.num_rollout_engines,
            kv_backend=a.kv_backend,
            kv_fsync=a.kv_fsync,
            kv_block_size=a.kv_block_size,
            kv_dtype=a.kv_dtype,
            kv_page_bytes=a.kv_page_bytes,
            kv_l1_pages=a.kv_l1_pages,
            kv_l2_pages=a.kv_l2_pages,
            kv_batch_pages=a.kv_batch_pages,
            kv_write_through=a.kv_write_through,
            kv_verify_bytes=a.kv_verify_bytes,
            kv_invalidation_mode=a.kv_invalidation_mode,
            query_cache_enabled=a.query_cache_enabled,
            agentx_max_traces=a.agentx_max_traces,
            agentx_max_turns=a.agentx_max_turns,
            eic_instance_id=a.eic_instance_id,
            eic_endpoint=a.eic_endpoint,
            eic_namespace=a.eic_namespace,
            eic_flag_file=a.eic_flag_file,
            mooncake_master=a.mooncake_master,
            reshard_tp=reshard.get("tp") if reshard else None,
            reshard_dp=(
                reshard.get("dp", reshard.get("dp_shard")) if reshard else None
            ),
            reshard_pp=reshard.get("pp") if reshard else None,
            cold_seed_ckpt=a.cold_seed,
            auto_timing=a.auto_timing,
            simulate_sleep=a.simulate_sleep,
            namespaced_radix_cache=a.namespaced_radix_cache,
            keep_artifacts=a.keep_checkpoints,
            trainer_mode=a.trainer_mode,
            ray_cpus=a.ray_cpus,
            timeout_s=a.timeout_s,
        )
        _print_miles_full_summary(rep)
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0

    if a.cmd in ("rl", "compare-real"):
        par, reshard = _parse_parallel(a)
        fmt = "dcp" if a.engine == "native-dcp" else a.format
        tok_path = (
            a.tokenizer
            or a.hf_config
            or (Path(a.model) if Path(a.model).exists() else None)
        )
        rep = run_rl_simulation(
            model_cfg=model_cfg,
            engine=a.engine,
            fmt=fmt,
            state=a.state,
            device=a.device,
            sink=a.sink,
            pattern=a.pattern,
            parallel=par,
            target_root=a.target_root,
            cold_load_model=not a.no_cold_load,
            cold_load_dir=a.cold_ckpt,
            rl_steps=a.rl_steps,
            save_interval=a.save_interval,
            rollout_s=a.rollout_s,
            train_s=a.train_s,
            update_weights_s=a.update_weights_s,
            auto_timing=a.auto_timing,
            gpu_tflops=a.gpu_tflops,
            link_gbps=a.link_gbps,
            simulate_sleep=not a.no_sleep,
            reshard=reshard,
            post_reshard_steps=a.post_reshard_steps,
            global_steps=a.global_steps,
            prompt_data=a.prompt_data,
            inline_prompts=a.prompt,
            input_key=a.input_key,
            label_key=a.label_key,
            tokenizer_path=tok_path,
            apply_chat_template=a.apply_chat_template,
            rollout_shuffle=a.rollout_shuffle,
            rollout_batch_size=a.rollout_batch_size,
            n_samples_per_prompt=a.n_samples_per_prompt,
            max_prompt_len=a.rollout_max_prompt_len,
            max_response_len=a.rollout_max_response_len,
            micro_batch_size=a.micro_batch_size,
            rm_type=a.rm_type,
            advantage_estimator=a.advantage_estimator,
            rollout_mode=a.rollout_mode,
            ring_mib=a.ring_mib,
            trace_io=a.trace_io,
            allow_divergent_replicas=a.allow_divergent_replicas,
            compute_pause_ms=a.compute_pause_ms,
            native_fsync=a.native_fsync,
            native_threads=a.native_threads,
            keep_checkpoints=a.keep_checkpoints,
            instrument=not a.no_instrument,
            accessor_gbps=a.accessor_gbps,
            callwatch_dir=a.callwatch_dir,
        )
        if a.cmd == "rl":
            _print_rl_summary(rep)
            out_payload = rep
        else:
            cmp_rep = compare_real_rl_trace(
                real_trace_dir=a.real_trace_dir,
                sim_report=rep,
                cw_meta_dir=a.cw_meta_dir or a.callwatch_dir,
            )
            _print_real_comparison(cmp_rep)
            out_payload = {"rl_report": rep, "comparison": cmp_rep}
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(out_payload, indent=2))
        return 0

    if a.cmd == "align":
        par, reshard = _parse_parallel(a)
        fmt = "dcp" if a.engine == "native-dcp" else a.format
        rep = run_alignment(
            model_cfg=model_cfg,
            engine=a.engine,
            fmt=fmt,
            state=a.state,
            parallel=par,
            target_root=a.target_root,
            reshard=reshard,
            ring_mib=a.ring_mib,
            sim_sink=a.sink,
            sim_pattern=a.pattern,
            allow_divergent_replicas=a.allow_divergent_replicas,
            with_callwatch=not a.no_callwatch,
            accessor_gbps=a.accessor_gbps,
        )
        print(
            f"\n[ckpt-sim align] model={rep['model']} engine={rep['engine']} fmt={rep['format']} "
            f"state={rep['state']} accessor_gbps={rep['accessor_gbps']}"
        )
        for item in rep["perf_comparison"]:
            print(
                f"  {item['phase']:12s} GPU={item['gpu_wall_s']:.3f}s Meta={item['meta_wall_s']:.3f}s "
                f"ratio={item['wall_ratio_meta_over_gpu']:.3f}x "
                f"file_io_exact={item['file_io_exact_match']} disk_diff={item['disk_bytes_diff']}B "
                f"files=({item['gpu_disk_files']},{item['meta_disk_files']}) "
                f"bytes=({item['gpu_disk_bytes']},{item['meta_disk_bytes']}) "
                f"strided=({item['gpu_strided_calls']},{item['meta_strided_calls']})"
            )
            for st_name, st_vals in item["stages"].items():
                print(
                    f"    stage {st_name:16s}: gpu={st_vals['gpu_s']:.4f}s meta={st_vals['meta_s']:.4f}s"
                )
        cw = rep["callwatch_comparison"]
        if cw.get("enabled"):
            for pname, pcmp in cw["rank0_phases"].items():
                tc = pcmp["transfer_core"]
                core = pcmp["core"]
                print(
                    f"  [callwatch {pname}] filter=({pcmp['filter_gpu']},{pcmp['filter_meta']}) "
                    f"transfer_core={tc['shared_targets']}/{tc['gpu_targets']} "
                    f"tc_target_exact={tc['target_set_exact_match']} tc_stack_exact={tc['stack_set_exact_match']} "
                    f"tc_count_diffs={len(tc['target_count_mismatches'])} "
                    f"core={core['shared_targets']}/{core['gpu_targets']} "
                    f"tc_only_gpu={tc['only_gpu_targets']} tc_only_meta={tc['only_meta_targets']}"
                )
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(rep, indent=2))
        return 0

    if a.cmd == "run":
        par, reshard = _parse_parallel(a)
        fmt = "dcp" if a.engine == "native-dcp" else a.format
        report = run_benchmark(
            model_cfg=model_cfg,
            engine=a.engine,
            fmt=fmt,
            state=a.state,
            device=a.device,
            sink=a.sink,
            pattern=a.pattern,
            parallel=par,
            target_root=a.target_root,
            reshard=reshard,
            ring_mib=a.ring_mib,
            trace_io=a.trace_io,
            allow_divergent_replicas=a.allow_divergent_replicas,
            compute_pause_ms=a.compute_pause_ms,
            native_fsync=a.native_fsync,
            native_threads=a.native_threads,
            keep_checkpoints=a.keep_checkpoints,
            instrument=not a.no_instrument,
            accessor_gbps=a.accessor_gbps,
        )
        _print_summary(report)
        if a.out_json is not None:
            a.out_json.parent.mkdir(parents=True, exist_ok=True)
            a.out_json.write_text(json.dumps(report, indent=2))
        return 0

    reports = []
    orig_layout = a.layout_family
    for item in a.specs.split(","):
        eng, _, fmt = item.strip().partition(":")
        if not fmt:
            fmt = "dcp" if eng == "native-dcp" else "safetensors"
        a.engine = eng
        a.layout_family = "fsdp2" if eng == "gdcp-fsdp2" else orig_layout
        par, reshard = _parse_parallel(a)
        rep = run_benchmark(
            model_cfg=model_cfg,
            engine=eng,
            fmt=fmt,
            state=a.state,
            device=a.device,
            sink=a.sink,
            pattern=a.pattern,
            parallel=par,
            target_root=a.target_root,
            reshard=reshard,
            ring_mib=a.ring_mib,
            trace_io=a.trace_io,
            allow_divergent_replicas=a.allow_divergent_replicas,
            compute_pause_ms=a.compute_pause_ms,
            native_fsync=a.native_fsync,
            native_threads=a.native_threads,
            keep_checkpoints=a.keep_checkpoints,
            instrument=not a.no_instrument,
            accessor_gbps=a.accessor_gbps,
        )
        _print_summary(rep)
        reports.append(rep)
    if a.out_json is not None:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(reports, indent=2))
    return 0


def main_rl(argv: list[str] | None = None) -> int:
    import sys

    args = sys.argv[1:] if argv is None else argv
    return main(["rl", *args])


def main_miles_full(argv: list[str] | None = None) -> int:
    import sys

    args = sys.argv[1:] if argv is None else argv
    return main(["miles-full", *args])


def main_align_miles(argv: list[str] | None = None) -> int:
    import sys

    args = sys.argv[1:] if argv is None else argv
    return main(["align-miles", *args])


if __name__ == "__main__":
    raise SystemExit(main())
