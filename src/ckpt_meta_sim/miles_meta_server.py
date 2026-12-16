"""Meta-SGLang HTTP server driving Radix KV Cache, Query Cache, and KVStorageAdapter."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from fastapi import Request
except ImportError:  # pragma: no cover
    Request = Any  # type: ignore[assignment,misc]

from .kv_cache_sim import (
    SimulatedKVCacheManager,
    compute_kv_page_bytes,
    token_ids_to_block_keys,
    trace_hashes_to_block_keys,
)
from .kv_storage import KVStorageAdapter, QueryCacheStore, make_kv_adapter
from .models import resolve_model_config


@dataclass
class MetaSGLangConfig:
    model: str = "qwen3-4b"
    hf_config: str | None = None
    kv_backend: str = "posix"
    kv_root: str = "./tmp-kv"
    kv_fsync: bool = False
    kv_block_size: int = 64
    kv_dtype: str = "bf16"
    kv_tp_size: int = 1
    kv_page_bytes: int | None = None
    kv_l1_pages: int = 256
    kv_l2_pages: int = 1024
    kv_batch_pages: int = 32
    kv_write_through: bool = True
    kv_verify_bytes: bool = False
    kv_invalidation_mode: str = "namespace"
    query_cache_enabled: bool = True
    query_cache_namespace: str = "query_cache"
    eic_instance_id: str = "default"
    eic_endpoint: str = "127.0.0.1:8080"
    eic_namespace: str = ""
    eic_flag_file: str = ""
    mooncake_master: str = "127.0.0.1:50051"
    world_size: int = 1
    host: str = "127.0.0.1"
    port: int = 30000
    stats_out_json: str | None = None


def create_meta_sglang_app(
    cfg: MetaSGLangConfig,
    *,
    adapter: KVStorageAdapter | None = None,
):
    """Create FastAPI app implementing SGLang + OpenAI HTTP contract backed by KV & Query Cache."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, PlainTextResponse

    model_cfg = resolve_model_config(cfg.model, hf_config=cfg.hf_config)
    page_bytes = compute_kv_page_bytes(
        model_cfg,
        block_size=cfg.kv_block_size,
        kv_dtype=cfg.kv_dtype,
        tp_size=cfg.kv_tp_size,
        override_page_bytes=cfg.kv_page_bytes,
    )
    kv_adapter = adapter or make_kv_adapter(
        cfg.kv_backend,
        root=Path(cfg.kv_root),
        fsync=cfg.kv_fsync,
        kv_page_bytes=page_bytes,
        eic_instance_id=cfg.eic_instance_id,
        eic_endpoint=cfg.eic_endpoint,
        eic_namespace=cfg.eic_namespace,
        eic_flag_file=cfg.eic_flag_file,
        mooncake_master=cfg.mooncake_master,
    )
    kv_mgr = SimulatedKVCacheManager(
        kv_adapter,
        page_bytes=page_bytes,
        block_size=cfg.kv_block_size,
        l1_max_pages=cfg.kv_l1_pages,
        l2_max_pages=cfg.kv_l2_pages,
        batch_pages=cfg.kv_batch_pages,
        write_through=cfg.kv_write_through,
        verify_bytes=cfg.kv_verify_bytes,
        invalidation_mode=cfg.kv_invalidation_mode,
    )
    qcache = QueryCacheStore(
        kv_adapter,
        namespace=cfg.query_cache_namespace,
        enabled=cfg.query_cache_enabled,
    )
    state_lock = threading.Lock()
    runtime = {
        "weight_version": "0",
        "paused": False,
        "requests_served": 0,
        "agentx_turns_served": 0,
        "rollout_output_store_writes": 0,
        "model_cfg": model_cfg.name,
    }

    def _synthesize_response(
        prompt_ids: list[int],
        *,
        out_len: int,
        seed_text: str,
        cached_tokens: int,
        include_logprobs: bool,
        kv_outcome: dict[str, Any],
        query_cache_hit: bool,
    ) -> dict[str, Any]:
        h = hashlib.blake2b(seed_text.encode("utf-8"), digest_size=8).digest()
        base = int.from_bytes(h, "little") % max(256, model_cfg.vocab_size - 64)
        out_ids = [100 + ((base + i * 37) % max(256, model_cfg.vocab_size - 128)) for i in range(out_len)]
        text = f"[meta-sglang out={out_len} cached={cached_tokens} qhit={int(query_cache_hit)}]"
        meta_info: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "finish_reason": {"type": "stop", "length": out_len},
            "weight_version": runtime["weight_version"],
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": out_len,
            "cached_tokens": cached_tokens,
            "query_cache_hit": query_cache_hit,
            "kv_outcome": kv_outcome,
        }
        if include_logprobs:
            meta_info["output_token_logprobs"] = [[-0.25, tok, None] for tok in out_ids]
        return {"text": text, "output_ids": out_ids, "meta_info": meta_info}

    def _run_turn(payload: dict[str, Any]) -> dict[str, Any]:
        extra_key = payload.get("extra_key")
        sampling = payload.get("sampling_params") or {}
        max_new = int(
            sampling.get("max_new_tokens")
            or payload.get("max_tokens")
            or payload.get("agentx_out_len")
            or 64
        )
        max_new = max(1, min(max_new, 2048))

        raw_ids = payload.get("input_ids")
        if raw_ids is not None:
            prompt_ids = [int(x) for x in raw_ids]
        else:
            raw_text = str(payload.get("text") or json.dumps(payload.get("messages") or ""))
            words = raw_text.encode("utf-8")
            # Compact deterministic token projection when called directly via /v1/chat/completions or text.
            n_toks = max(1, (len(words) + 3) // 4)
            prompt_ids = [
                10 + ((words[i % len(words)] * 131 + i) % max(256, model_cfg.vocab_size - 64))
                for i in range(n_toks)
            ]

        agentx_meta = payload.get("agentx") or {}
        trace_id = agentx_meta.get("trace_id") or payload.get("agentx_trace_id")
        turn_idx = agentx_meta.get("turn_idx", payload.get("agentx_turn_idx", 0))
        hash_ids = agentx_meta.get("hash_ids") or payload.get("agentx_hash_ids")
        trace_bs = int(agentx_meta.get("block_size") or cfg.kv_block_size)
        in_len = int(agentx_meta.get("in_len") or len(prompt_ids))
        out_len = int(agentx_meta.get("out_len") or max_new)
        resp_len = max(1, min(max_new, out_len)) if sampling.get("max_new_tokens") else out_len

        if trace_id and hash_ids is not None:
            block_keys = trace_hashes_to_block_keys(
                str(trace_id),
                hash_ids,
                block_size=trace_bs,
                namespace=str(extra_key or ""),
                weight_version=kv_mgr.weight_version,
                invalidation_mode=cfg.kv_invalidation_mode,
            )
            prompt_sig = f"agentx:{trace_id}:{turn_idx}:{len(hash_ids)}:{hash_ids[-1] if hash_ids else 0}"
        else:
            ns_salt = f"{extra_key or ''}|wv={kv_mgr.weight_version}" if cfg.kv_invalidation_mode == "namespace" else str(extra_key or "")
            block_keys = token_ids_to_block_keys(
                prompt_ids, block_size=cfg.kv_block_size, namespace=ns_salt
            )
            prompt_sig = block_keys[-1] if block_keys else "empty"

        qkey = QueryCacheStore.build_key(
            model_name=model_cfg.name,
            weight_version=kv_mgr.weight_version,
            kv_namespace=str(extra_key or ""),
            prompt_sig=prompt_sig,
        )
        cached_resp = qcache.lookup(qkey)
        kv_outcome = kv_mgr.process_turn(
            prompt_keys=block_keys,
            output_tokens=out_len,
            turn_tag=f"{trace_id or 'req'}_{turn_idx}_{runtime['requests_served']}",
        )
        cached_tokens = min(in_len, kv_outcome.cached_tokens)

        with state_lock:
            runtime["requests_served"] += 1
            if trace_id:
                runtime["agentx_turns_served"] += 1

        if cached_resp is not None:
            resp = dict(cached_resp)
            mi = dict(resp.get("meta_info") or {})
            mi["query_cache_hit"] = True
            mi["cached_tokens"] = cached_tokens
            mi["kv_outcome"] = kv_outcome.to_dict()
            mi["weight_version"] = runtime["weight_version"]
            if bool(payload.get("return_logprob", True)) and "output_token_logprobs" not in mi:
                out_ids = list(resp.get("output_ids") or [])[:resp_len]
                mi["output_token_logprobs"] = [[-0.25, int(tok), None] for tok in out_ids]
                resp["output_ids"] = out_ids
            resp["meta_info"] = mi
            return resp

        resp = _synthesize_response(
            prompt_ids,
            out_len=resp_len,
            seed_text=prompt_sig,
            cached_tokens=cached_tokens,
            include_logprobs=bool(payload.get("return_logprob", True)),
            kv_outcome=kv_outcome.to_dict(),
            query_cache_hit=False,
        )
        # Store compact query result entry without bloated logprob array so QueryCache mirrors real response objects.
        qcache.store(
            qkey,
            {
                "text": resp["text"],
                "output_ids": resp["output_ids"],
                "meta_info": {
                    "id": resp["meta_info"]["id"],
                    "finish_reason": resp["meta_info"]["finish_reason"],
                    "prompt_tokens": in_len,
                    "completion_tokens": resp_len,
                },
            },
        )
        return resp

    app = FastAPI(title="ckpt-meta-sim Meta-SGLang Server")

    @app.get("/health")
    @app.get("/health_generate")
    async def health():
        return {"status": "ok"}

    @app.get("/get_model_info")
    @app.get("/model_info")
    async def model_info():
        return {
            "model_path": cfg.hf_config or cfg.model,
            "is_generation": True,
            "weight_version": runtime["weight_version"],
        }

    @app.get("/get_weight_version")
    @app.get("/weight_version")
    async def get_weight_version():
        return {"weight_version": runtime["weight_version"]}

    @app.get("/get_server_info")
    @app.get("/server_info")
    async def get_server_info():
        return {
            "model_path": cfg.hf_config or cfg.model,
            "weight_version": runtime["weight_version"],
            "disaggregation_mode": "null",
            "disaggregation_bootstrap_port": None,
            "internal_states": [
                {
                    "world_size": int(cfg.world_size),
                    "memory_usage": {"kvcache": 0.0, "weights": 0.0},
                }
            ],
        }

    @app.get("/parallelism_config")
    async def parallelism_config():
        return {
            "tp_size": int(cfg.kv_tp_size),
            "dp_size": 1,
            "pp_size": 1,
            "ep_size": 1,
            "world_size": int(cfg.world_size),
        }

    @app.get("/get_remote_instance_transfer_engine_info")
    async def get_remote_instance_transfer_engine_info():
        return {"status": "ok"}

    @app.post("/generate")
    async def generate(request: Request):
        body = await request.json()
        return JSONResponse(_run_turn(body))

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        res = _run_turn(body)
        return JSONResponse(
            {
                "id": f"chatcmpl-{res['meta_info']['id']}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", model_cfg.name),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res["text"]},
                        "finish_reason": "length",
                        "meta_info": res["meta_info"],
                    }
                ],
                "usage": {
                    "prompt_tokens": res["meta_info"]["prompt_tokens"],
                    "completion_tokens": res["meta_info"]["completion_tokens"],
                    "total_tokens": res["meta_info"]["prompt_tokens"] + res["meta_info"]["completion_tokens"],
                },
            }
        )

    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        text = body.get("prompt") or json.dumps(body.get("messages") or "")
        n = max(1, (len(str(text)) + 3) // 4)
        return {"tokens": list(range(10, 10 + n)), "count": n}

    @app.post("/flush_cache")
    @app.get("/flush_cache")
    async def flush_cache():
        kv_mgr.flush_cache(clear_l3=False)
        return PlainTextResponse("Cache flushed.\n")

    @app.post("/release_memory_occupation")
    async def release_memory():
        offloaded = kv_mgr.offload_to_storage()
        return {"status": "ok", "offloaded_kv_bytes": offloaded}

    @app.post("/resume_memory_occupation")
    async def resume_memory():
        return {"status": "ok"}

    @app.post("/init_weights_update_group")
    @app.post("/destroy_weights_update_group")
    @app.post("/update_weights_from_tensor")
    @app.post("/update_weights_from_disk")
    @app.post("/update_weights_from_distributed")
    @app.post("/begin_weight_update")
    @app.post("/end_weight_update")
    @app.post("/pull_weights")
    @app.post("/weights_checker")
    @app.post("/load_lora_adapter")
    @app.post("/register_lora_adapter")
    @app.post("/load_lora_adapter_from_tensors")
    @app.post("/load_lora_adapter_from_distributed")
    @app.post("/start_profile")
    @app.post("/stop_profile")
    async def weights_noop():
        return {"success": True, "message": "meta weight update accepted"}

    @app.post("/update_weight_version")
    async def update_weight_version(request: Request):
        raw = await request.body()
        body = json.loads(raw) if raw else {}
        new_ver = str(body.get("new_version") or body.get("weight_version") or int(runtime["weight_version"]) + 1)
        runtime["weight_version"] = new_ver
        kv_mgr.on_weight_update(new_ver)
        return {"success": True, "weight_version": new_ver}

    @app.post("/pause_generation")
    async def pause_gen():
        runtime["paused"] = True
        return {"status": "paused"}

    @app.post("/continue_generation")
    async def continue_gen():
        runtime["paused"] = False
        return {"status": "running"}

    @app.post("/abort_request")
    async def abort_req():
        return {"status": "aborted"}

    @app.get("/sim_stats")
    async def sim_stats():
        snap = {
            "runtime": dict(runtime),
            "kv_cache": kv_mgr.stats(),
            "query_cache": qcache.stats(),
            "kv_storage": kv_adapter.stats(),
        }
        if cfg.stats_out_json:
            p = Path(cfg.stats_out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        return snap

    @app.on_event("shutdown")
    def _on_shutdown():
        if cfg.stats_out_json:
            p = Path(cfg.stats_out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            snap = {
                "runtime": dict(runtime),
                "kv_cache": kv_mgr.stats(),
                "query_cache": qcache.stats(),
                "kv_storage": kv_adapter.stats(),
            }
            p.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        kv_adapter.close()

    return app


def run_meta_sglang_server(cfg: MetaSGLangConfig) -> None:
    import uvicorn

    app = create_meta_sglang_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="meta-sglang-server")
    p.add_argument("--config-json", type=Path, required=True)
    args = p.parse_args(argv)
    raw = json.loads(args.config_json.read_text(encoding="utf-8"))
    cfg = MetaSGLangConfig(**raw)
    run_meta_sglang_server(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
