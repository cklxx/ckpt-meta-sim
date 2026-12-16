"""Miles `--custom-generate-function-path` replaying multi-turn AgentX traces over HTTP."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import compute_routing_headers
from miles.utils.http_utils import post
from miles.utils.types import Sample


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Drive all turns of an AgentX trajectory through MilesRouter -> MetaSGLangServer."""
    args = input.args
    sample = deepcopy(input.sample)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    agentx_info: dict[str, Any] = sample.metadata.get("agentx") or {}
    turns = agentx_info.get("turns") or []
    trace_id = agentx_info.get("trace_id") or f"sample_{sample.index}"
    block_size = int(agentx_info.get("block_size") or 64)

    max_prompt_cap = int(getattr(args, "rollout_max_prompt_len", None) or 2048)
    max_resp_cap = int(getattr(args, "rollout_max_response_len", None) or 512)
    base_tokens = list(sample.tokens) if sample.tokens else [10, 11, 12]
    # Keep trainer microbatch tensor sizes bounded on CPU while sending full AgentX block keys to KV storage.
    if len(base_tokens) > max_prompt_cap:
        base_tokens = base_tokens[:max_prompt_cap]
    sample.tokens = list(base_tokens)
    sample.loss_mask = []
    sample.rollout_log_probs = []
    sample.response = ""
    sample.response_length = 0

    if not turns:
        turns = [
            {
                "turn_idx": 0,
                "in_len": len(sample.tokens),
                "out_len": min(max_resp_cap, 64),
                "hash_ids": list(range(max(1, (len(sample.tokens) + block_size - 1) // block_size))),
            }
        ]

    headers = compute_routing_headers(args, sample)
    turn_kv_summaries: list[dict[str, Any]] = []
    qcache_hits = 0

    turn_token_budget = max(1, max_resp_cap // max(1, len(turns)))
    for t in turns:
        raw_out_len = max(1, int(t.get("out_len", 64)))
        capped_new = min(raw_out_len, turn_token_budget)
        payload: dict[str, Any] = {
            "input_ids": sample.tokens,
            "sampling_params": {
                **input.sampling_params,
                "max_new_tokens": capped_new,
            },
            "return_logprob": True,
            "agentx": {
                "trace_id": trace_id,
                "turn_idx": int(t.get("turn_idx", 0)),
                "block_size": block_size,
                "in_len": int(t.get("in_len", len(sample.tokens))),
                "out_len": raw_out_len,
                "hash_ids": t.get("hash_ids") or [],
            },
        }
        if sample.kv_cache_namespace is not None:
            payload["extra_key"] = sample.kv_cache_namespace

        output = await post(url, payload, headers=headers)
        meta_info = output.get("meta_info") or {}
        if meta_info.get("query_cache_hit"):
            qcache_hits += 1
        if "kv_outcome" in meta_info:
            turn_kv_summaries.append(meta_info["kv_outcome"])

        if "output_token_logprobs" in meta_info:
            new_tokens = [int(item[1]) for item in meta_info["output_token_logprobs"]]
            new_lps = [float(item[0]) for item in meta_info["output_token_logprobs"]]
        else:
            new_tokens = [int(x) for x in output.get("output_ids", [])][:capped_new]
            new_lps = [-0.25] * len(new_tokens)

        keep = len(new_tokens)
        sample.tokens.extend(new_tokens)
        sample.loss_mask.extend([1] * keep)
        sample.rollout_log_probs.extend(new_lps)
        sample.response_length += keep
        sample.response += str(output.get("text", ""))
        sample.update_from_meta_info(args, meta_info)

    sample.status = Sample.Status.COMPLETED
    sample.reward = float(max(0.0, min(1.0, sample.response_length / max(1, max_resp_cap))))
    sample.metadata["agentx_kv_turns"] = len(turn_kv_summaries)
    sample.metadata["agentx_query_cache_hits"] = qcache_hits
    return GenerateFnOutput(samples=sample)
