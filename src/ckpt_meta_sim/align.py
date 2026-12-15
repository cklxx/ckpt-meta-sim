"""GPU vs Meta-Simulator API (callwatch) and Stage/Time/FileIO alignment utilities."""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models import ModelConfig
from .runner import run_benchmark

_ADAPTER_COMPUTE_FILES = frozenset(
    {
        "gdcp/adapters/torch_access.py",
        "gdcp/adapters/_megatron_optimizer.py",
    }
)

_TRANSPORT_BACKEND_FILES = frozenset(
    {
        "gdtensor_conn/coord.py",
    }
)


def _detect_gdcp_root() -> Path:
    import gdcp

    return Path(gdcp.__file__).resolve().parent.parent


def _rel_to_gdcp(path: str, gdcp_root: Path) -> str | None:
    if not path:
        return None
    p = Path(path)
    try:
        resolved = p.resolve()
        root_resolved = gdcp_root.resolve()
        if resolved == root_resolved or str(resolved).startswith(
            str(root_resolved) + "/"
        ):
            return resolved.relative_to(root_resolved).as_posix()
    except (ValueError, OSError):
        pass
    return None


def _gdcp_stack_key(
    frames: list[dict[str, Any]],
    gdcp_root: Path,
    *,
    scope: str,
) -> tuple[tuple[str, int, str], ...] | None:
    if not frames:
        return None
    leaf_rel = _rel_to_gdcp(str(frames[-1].get("path") or ""), gdcp_root)
    if leaf_rel is None:
        return None
    if scope in ("core", "transfer_core") and leaf_rel in _ADAPTER_COMPUTE_FILES:
        return None
    if scope == "transfer_core" and leaf_rel in _TRANSPORT_BACKEND_FILES:
        return None

    seq: list[tuple[str, int, str]] = []
    for fr in frames:
        rel = _rel_to_gdcp(str(fr.get("path") or ""), gdcp_root)
        if rel is None:
            continue
        if scope in ("core", "transfer_core") and rel in _ADAPTER_COMPUTE_FILES:
            continue
        if scope == "transfer_core" and rel in _TRANSPORT_BACKEND_FILES:
            continue
        seq.append(
            (rel, int(fr.get("line", 0)), str(fr.get("qualname") or fr.get("function")))
        )
    return tuple(seq) if seq else None


def _extract_gdcp_profile(
    data: dict[str, Any], gdcp_root: Path, *, scope: str
) -> tuple[dict[str, int], dict[tuple[tuple[str, int, str], ...], int]]:
    target_counts: dict[str, int] = defaultdict(int)
    stack_counts: dict[tuple[tuple[str, int, str], ...], int] = defaultdict(int)
    for hit in data.get("hits", []):
        frames = hit.get("frames", [])
        stack = _gdcp_stack_key(frames, gdcp_root, scope=scope)
        if not stack:
            continue
        cnt = int(hit.get("count", 1))
        rel_leaf, _, qname = stack[-1]
        target_counts[f"{rel_leaf}:{qname}"] += cnt
        stack_counts[stack] += cnt
    return dict(target_counts), dict(stack_counts)


def compare_callwatch_files(
    gpu_json: Path,
    meta_json: Path,
    *,
    gdcp_root: Path | None = None,
) -> dict[str, Any]:
    """Compare two `callwatch -f json` captures for GDCP API & call-stack alignment."""
    root = gdcp_root or _detect_gdcp_root()
    gpu_raw = json.loads(gpu_json.read_text())
    meta_raw = json.loads(meta_json.read_text())

    out: dict[str, Any] = {
        "gpu_stats": gpu_raw.get("stats", {}),
        "meta_stats": meta_raw.get("stats", {}),
        "filter_gpu": gpu_raw.get("filter"),
        "filter_meta": meta_raw.get("filter"),
    }
    for scope in ("transfer_core", "core", "all_gdcp"):
        g_t, g_s = _extract_gdcp_profile(gpu_raw, root, scope=scope)
        m_t, m_s = _extract_gdcp_profile(meta_raw, root, scope=scope)
        g_keys, m_keys = set(g_t), set(m_t)
        g_stacks, m_stacks = set(g_s), set(m_s)
        shared_t = sorted(g_keys & m_keys)
        count_diffs = {
            k: {"gpu": g_t[k], "meta": m_t[k]} for k in shared_t if g_t[k] != m_t[k]
        }
        out[scope] = {
            "gpu_targets": len(g_keys),
            "meta_targets": len(m_keys),
            "shared_targets": len(shared_t),
            "only_gpu_targets": sorted(g_keys - m_keys),
            "only_meta_targets": sorted(m_keys - g_keys),
            "target_set_exact_match": g_keys == m_keys,
            "gpu_stacks": len(g_stacks),
            "meta_stacks": len(m_stacks),
            "shared_stacks": len(g_stacks & m_stacks),
            "only_gpu_stacks": len(g_stacks - m_stacks),
            "only_meta_stacks": len(m_stacks - g_stacks),
            "stack_set_exact_match": g_stacks == m_stacks,
            "target_count_mismatches": count_diffs,
        }
    return out


def _compare_phase_metrics(
    phase_label: str,
    ref: dict[str, Any],
    sim: dict[str, Any],
) -> dict[str, Any]:
    ref_stages = ref.get("stages_max_s") or {}
    sim_stages = sim.get("stages_max_s") or {}
    all_stages = sorted(set(ref_stages) | set(sim_stages))
    stage_cmp = {
        k: {
            "gpu_s": float(ref_stages.get(k, 0.0)),
            "meta_s": float(sim_stages.get(k, 0.0)),
        }
        for k in all_stages
    }
    ref_io = ref["file_io"]
    sim_io = sim["file_io"]
    ref_wall = float(ref.get("barrier_wall_s") or ref["wall_s"])
    sim_wall = float(sim["wall_s"])
    file_io_exact = ref_io == sim_io and ref["disk_files"] == sim["disk_files"]
    disk_bytes_exact = int(ref["disk_bytes"]) == int(sim["disk_bytes"])
    disk_bytes_diff = abs(int(ref["disk_bytes"]) - int(sim["disk_bytes"]))
    ref_strided = int(ref.get("strided_calls", 0))
    sim_strided = int(sim.get("strided_calls", 0))
    return {
        "phase": phase_label,
        "sim_phase": sim.get("phase", phase_label),
        "gpu_wall_s": round(ref_wall, 4),
        "meta_wall_s": round(sim_wall, 4),
        "wall_ratio_meta_over_gpu": round(sim_wall / max(ref_wall, 1e-9), 3),
        "gpu_disk_files": int(ref["disk_files"]),
        "meta_disk_files": int(sim["disk_files"]),
        "gpu_disk_bytes": int(ref["disk_bytes"]),
        "meta_disk_bytes": int(sim["disk_bytes"]),
        "gpu_file_io": ref_io,
        "meta_file_io": sim_io,
        "file_io_exact_match": file_io_exact,
        "disk_bytes_exact_match": disk_bytes_exact,
        "disk_bytes_diff": disk_bytes_diff,
        "storage_io_exact_match": file_io_exact and disk_bytes_exact,
        "gpu_strided_calls": ref_strided,
        "meta_strided_calls": sim_strided,
        "strided_calls_exact_match": ref_strided == sim_strided,
        "gpu_range_calls": int(ref.get("range_calls", 0)),
        "meta_range_calls": int(sim.get("range_calls", 0)),
        "stages": stage_cmp,
    }


def _find_sim_phase(
    sim_report: dict[str, Any], candidates: tuple[str, ...]
) -> dict[str, Any] | None:
    by_name = {p["phase"]: p for p in sim_report.get("phases", [])}
    for c in candidates:
        if c in by_name:
            return by_name[c]
    for c in candidates:
        for pname, p in by_name.items():
            if c in pname:
                return p
    return None


def compare_real_rl_trace(
    *,
    real_trace_dir: Path | None = None,
    sim_report: dict[str, Any],
    pairs: list[dict[str, Any]] | None = None,
    cw_meta_dir: Path | None = None,
    gdcp_root: Path | None = None,
) -> dict[str, Any]:
    """Compare Real Miles RL perf/callwatch JSON ground truth against Meta RL simulation."""
    resolved_pairs: list[dict[str, Any]] = []
    if pairs is not None:
        resolved_pairs = list(pairs)
    elif real_trace_dir is not None:
        tdir = Path(real_trace_dir)
        auto_rules = [
            (
                "cold_load",
                "perf_*load_opt0*.json",
                "cw_*load_opt0*_rank0.json",
                ("cold_load_model",),
            ),
            (
                "tp2dp2_save",
                "perf_*tp2dp2_save_iter1*.json",
                "cw_*tp2dp2_cw_save_iter*_rank0.json",
                ("save_step_1", "save"),
            ),
            (
                "tp2dp2_resume_load",
                "perf_*tp2dp2_resume_load_opt1*.json",
                "cw_*tp2dp2_resume*_load_opt1*_rank0.json",
                ("load", "reshard_resume_load"),
            ),
            (
                "tp2dp2_resume_save",
                "perf_*tp2dp2_resume_save_iter2*.json",
                "cw_*tp2dp2_resume*_save_iter*_rank0.json",
                ("save_step_2", "post_reshard_save"),
            ),
            (
                "tp4dp1_reshard_load",
                "perf_*tp4dp1_reshard_load_opt1*.json",
                "cw_*tp4dp1_reshard*_load_opt1*_rank0.json",
                ("reshard_resume_load", "reshard_load"),
            ),
            (
                "tp4dp1_reshard_save",
                "perf_*tp4dp1_reshard_save_iter2*.json",
                "cw_*tp4dp1_reshard*_save_iter*_rank0.json",
                ("post_reshard_save", "save_step_2"),
            ),
        ]
        for label, perf_glob, cw_glob, sim_cands in auto_rules:
            perf_matches = sorted(tdir.glob(perf_glob))
            sim_ph = _find_sim_phase(sim_report, sim_cands)
            if not perf_matches or sim_ph is None:
                continue
            cw_matches = sorted(tdir.glob(cw_glob))
            meta_cw_file = (
                cw_meta_dir / f"{sim_ph['phase']}_rank_0.json"
                if cw_meta_dir is not None
                else None
            )
            resolved_pairs.append(
                {
                    "label": label,
                    "real_perf": perf_matches[0],
                    "sim_phase": sim_ph,
                    "real_cw": cw_matches[0] if cw_matches else None,
                    "meta_cw": meta_cw_file
                    if (meta_cw_file and meta_cw_file.is_file())
                    else None,
                }
            )
    else:
        raise ValueError("Either real_trace_dir or pairs must be provided")

    comparisons: list[dict[str, Any]] = []
    callwatch_comparisons: dict[str, Any] = {}
    root = gdcp_root or _detect_gdcp_root()

    for item in resolved_pairs:
        label = str(item["label"])
        real_raw = json.loads(Path(item["real_perf"]).read_text(encoding="utf-8"))
        sim_ph = (
            item["sim_phase"]
            if isinstance(item["sim_phase"], dict)
            else _find_sim_phase(sim_report, (str(item["sim_phase"]),))
        )
        if sim_ph is None:
            continue
        row = _compare_phase_metrics(label, real_raw, sim_ph)
        row["real_file"] = str(item["real_perf"])
        if "schema" in real_raw:
            row["real_schema"] = {
                "vocab": real_raw["schema"].get("vocab"),
                "rank0_param_count": real_raw["schema"].get("rank0_param_count"),
                "rank0_numel": real_raw["schema"].get("rank0_numel"),
                "opt_pgs": real_raw["schema"].get("pgs"),
                "extra_state": real_raw["schema"].get("extra_state"),
            }
        comparisons.append(row)

        rcw = item.get("real_cw")
        mcw = item.get("meta_cw")
        if (
            rcw is not None
            and mcw is not None
            and Path(rcw).is_file()
            and Path(mcw).is_file()
        ):
            callwatch_comparisons[label] = compare_callwatch_files(
                Path(rcw), Path(mcw), gdcp_root=root
            )

    return {
        "model": sim_report.get("model"),
        "engine": sim_report.get("engine"),
        "format": sim_report.get("format"),
        "real_trace_dir": str(real_trace_dir) if real_trace_dir is not None else None,
        "phases_compared": len(comparisons),
        "all_file_io_exact": bool(comparisons)
        and all(c["file_io_exact_match"] for c in comparisons),
        "all_disk_bytes_exact": bool(comparisons)
        and all(c["disk_bytes_exact_match"] for c in comparisons),
        "all_strided_exact": bool(comparisons)
        and all(c["strided_calls_exact_match"] for c in comparisons),
        "perf_comparison": comparisons,
        "callwatch_comparison": callwatch_comparisons,
    }


def run_alignment(
    *,
    model_cfg: ModelConfig,
    engine: str,
    fmt: str,
    state: str,
    parallel: dict[str, Any],
    target_root: Path,
    reshard: dict[str, Any] | None = None,
    ring_mib: int = 16,
    sim_sink: str = "ring",
    sim_pattern: str = "fast",
    allow_divergent_replicas: bool = False,
    with_callwatch: bool = True,
    accessor_gbps: float = 0.0,
) -> dict[str, Any]:
    """Run bare Time/Stage/FileIO comparison and (if installed) callwatch API diff."""
    target_root = target_root.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    gdcp_root = _detect_gdcp_root()

    gpu_perf = run_benchmark(
        model_cfg=model_cfg,
        engine=engine,
        fmt=fmt,
        state=state,
        device="cuda",
        sink="ring",
        pattern="fast",
        parallel=parallel,
        target_root=target_root / "gpu_perf",
        reshard=reshard,
        ring_mib=ring_mib,
        allow_divergent_replicas=allow_divergent_replicas,
        instrument=True,
    )
    meta_perf = run_benchmark(
        model_cfg=model_cfg,
        engine=engine,
        fmt=fmt,
        state=state,
        device="meta",
        sink=sim_sink,
        pattern=sim_pattern,
        parallel=parallel,
        target_root=target_root / "meta_perf",
        reshard=reshard,
        ring_mib=ring_mib,
        allow_divergent_replicas=allow_divergent_replicas,
        instrument=True,
        accessor_gbps=accessor_gbps,
    )

    perf_diff = [
        _compare_phase_metrics(gp["phase"], gp, mp)
        for gp, mp in zip(gpu_perf["phases"], meta_perf["phases"], strict=True)
    ]

    cw_available = importlib.util.find_spec("callwatch") is not None
    cw_diff: dict[str, Any] = {}
    if with_callwatch and cw_available:
        cw_gpu_dir = target_root / "callwatch_gpu"
        cw_meta_dir = target_root / "callwatch_meta"
        allowed = [str(gdcp_root)]
        gpu_cw = run_benchmark(
            model_cfg=model_cfg,
            engine=engine,
            fmt=fmt,
            state=state,
            device="cuda",
            sink="ring",
            pattern="fast",
            parallel=parallel,
            target_root=target_root / "gpu_cw",
            reshard=reshard,
            ring_mib=ring_mib,
            allow_divergent_replicas=allow_divergent_replicas,
            instrument=False,
            callwatch_dir=cw_gpu_dir,
            callwatch_allowed_dirs=allowed,
        )
        meta_cw = run_benchmark(
            model_cfg=model_cfg,
            engine=engine,
            fmt=fmt,
            state=state,
            device="meta",
            sink=sim_sink,
            pattern=sim_pattern,
            parallel=parallel,
            target_root=target_root / "meta_cw",
            reshard=reshard,
            ring_mib=ring_mib,
            allow_divergent_replicas=allow_divergent_replicas,
            instrument=False,
            callwatch_dir=cw_meta_dir,
            callwatch_allowed_dirs=allowed,
        )
        phases_cw: dict[str, Any] = {}
        for gp in gpu_cw["phases"]:
            pname = gp["phase"]
            g_file = cw_gpu_dir / f"{pname}_rank_0.json"
            m_file = cw_meta_dir / f"{pname}_rank_0.json"
            if g_file.is_file() and m_file.is_file():
                phases_cw[pname] = compare_callwatch_files(
                    g_file, m_file, gdcp_root=gdcp_root
                )
        cw_diff = {
            "enabled": True,
            "gdcp_root": str(gdcp_root),
            "gpu_bare_cw_wall_s": {p["phase"]: p["wall_s"] for p in gpu_cw["phases"]},
            "meta_bare_cw_wall_s": {p["phase"]: p["wall_s"] for p in meta_cw["phases"]},
            "rank0_phases": phases_cw,
        }
    else:
        cw_diff = {"enabled": False, "callwatch_installed": cw_available}

    return {
        "model": model_cfg.name,
        "engine": engine,
        "format": fmt,
        "state": state,
        "parallel": parallel,
        "reshard": reshard,
        "sim_sink": sim_sink,
        "sim_pattern": sim_pattern,
        "accessor_gbps": accessor_gbps,
        "perf_comparison": perf_diff,
        "callwatch_comparison": cw_diff,
        "gpu_report": gpu_perf,
        "meta_report": meta_perf,
    }
