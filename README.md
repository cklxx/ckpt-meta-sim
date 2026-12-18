# ckpt-meta-sim

Pure-CPU `device="meta"` distributed checkpoint storage stress simulator covering:

- **`gdcp-megatron`**: Megatron `TP / DP / PP / EP`, `StridedShard` (SwiGLU `linear_fc1`), `VocabParallelEmbedding` padding, tied embeddings, and `DistributedOptimizer` (`safetensors` / `dcp` / `hf`).
- **`gdcp-fsdp2`**: PyTorch FSDP2 (`dp_replicate × dp_shard × tp`, `placement_policy=default|shard1|mixed-o-proj`) + AdamW / FP32 master / ZeRO flat states.
- **`native-dcp`**: PyTorch native `torch.distributed.checkpoint` with bounded 4 MiB chunked `DefaultSavePlanner` / `DefaultLoadPlanner`.

## Key Features

- **Zero GPU required**: All parameters and non-scalar optimizer states sit on `torch.device("meta")` while driving multi-rank `gloo` collectives and real storage writes/reads.
- **Bounded CPU RAM**: Uses [`MetaStorageAccessor`](src/ckpt_meta_sim/meta_accessor.py) with a fixed ring buffer (`--ring-mib`, default `16 MiB`), implementing both range callbacks and GDCP's strided fast path (`_read_strided_to_buffer` / `_write_strided_from_buffer`) plus bounded `packed_digest`. Can stress-test 56 GB (`qwen3-4b`) or 400+ GB (`qwen3-32b`) checkpoints without allocating full weights in RAM.
- **Two Sinks**:
  - `--sink check` (`--pattern pos`): deterministic SplitMix64 global-offset verification, including cross-topology elastic resharding (`--reshard-tp / --reshard-dp / --reshard-pp`).
  - `--sink ring` (`--pattern fast|zero`): peak storage-throughput mode with zero per-byte load check and optional `--allow-divergent-replicas` / `--compute-pause-ms`.
- **Non-intrusive `FileIO` telemetry**: Captures wall time, stage breakdown (`cpu_plan_s`, `collective_s`, `metadata_io_s`, `payload_io_s`, `accessor_s`, `commit_s`), `pread`/`pwrite` counts/bytes (without disabling `os.preadv` or coalesced reads), and per-rank peak RSS.

## Setup

Default local install (auto-discovers sibling `../gdcp` or `GDCP_HOME`):

```bash
uv sync --extra dev
```

Or install from remote PR #3 branch if standalone:

```bash
pip install "ckpt-meta-sim[gdcp-git] @ ."
```

## Quickstart (CPU)

```bash
# List presets & checkpoint volumes
uv run ckpt-sim presets

# Side-by-side matrix (gdcp-megatron, gdcp-fsdp2, native-dcp) on pure CPU with elastic resharding
uv run ckpt-sim matrix \
  --target-root ./tmp-ckpt \
  --model small --tp 2 --dp 2 --reshard-tp 1 --reshard-dp 4 \
  --state adamw-master --sink check --pattern pos

# High-throughput storage stress mode (Qwen3-4B 56GB logical checkpoint on CPU, bounded ring)
uv run ckpt-sim run \
  --target-root /mnt/target/ckpt \
  --engine gdcp-megatron --model qwen3-4b \
  --tp 4 --dp 2 --format safetensors \
  --sink ring --pattern fast --allow-divergent-replicas
```

## Real-GPU vs Meta-Simulator Alignment (`--device cuda` / `--accessor-gbps` / `align`)

On an NVIDIA GPU node with `gdcp` and optional `callwatch` (`https://github.com/lixinqi/callwatch`) installed, `ckpt-sim align` compares Real GPU (`--device cuda`, NCCL, unpatched `gdcp` `data_accessor=None`) side-by-side with Meta Simulator (`--device meta`, Gloo, `MetaStorageAccessor`):

- **Callstack / API equivalence (`callwatch`)**: Uses `torchrun --no-python ... -m callwatch` to diff `gdcp/` call targets, call stacks, and `strided_calls` (`transfer_core`, `core`, `all_gdcp`).
- **Storage `FileIO` parity**: Verifies exact `pread`/`pwrite` ops, syscall byte counts, and shard file counts.
- **Stage & Wall-Clock calibration (`--accessor-gbps`)**: Optional per-rank Meta accessor staging + communication bandwidth pacing in GB/s (`1e9 B/s`, e.g., `--accessor-gbps 0.54` for Megatron or `2.25` for FSDP2 on 8x H20) so Save, Load, and Reshard end-to-end wall times match Real GPU closely (~0.9x–1.1x).

```bash
# Compare Real GPU vs Meta Simulator (FileIO + Stage/Wall + callwatch API)
ckpt-sim align \
  --target-root /mnt/target/align_tmp \
  --engine gdcp-megatron --model qwen3-4b \
  --tp 4 --dp 2 --reshard-tp 2 --reshard-dp 4 \
  --accessor-gbps 0.54 \
  --out-json ./qwen3_4b_mega_align.json
```

## Full Miles RL Pipeline on CPU (`device="meta"`) with Any Model & Any Text

`ckpt-sim rl` / `miles-meta-rl` runs the complete Miles RL lifecycle on CPU without GPUs:

- **Arbitrary HuggingFace Model**: `--model /path/to/hf_model` (or `config.json`) / `--hf-config` auto-loads architecture (`qk_layernorm`, GQA, vocab padding, MoE experts) on `device="meta"`.
- **Arbitrary Text / Prompts**: `--prompt-data <prompts.jsonl|.json|.txt>` or inline `--prompt "..."` using real HF tokenizer (`tokenizer.json` / `AutoTokenizer`) or offline deterministic CPU fallback, ChatML template (`--apply-chat-template`), CPU Mock-SGLang Rollout (`inproc` or local HTTP `/generate`), configurable reward (`--rm-type math|length|echo`), GRPO group advantage normalization, and microbatch packing.
- **Persistent Meta Actor + Storage + Elastic Reshard**: `Cold Load -> [Rollout + Actor Train (extra_state.iteration) + Periodic GDCP/DCP Save + UpdateWeights]* -> (Optional Elastic Reshard Recovery)`.

```bash
# Any HF model + custom text/JSONL + GRPO + Meta Megatron RL loop on CPU
uv run miles-meta-rl \
  --target-root ./tmp-miles-rl \
  --model /path/to/Qwen3-4B \
  --prompt-data ./prompts.jsonl \
  --engine gdcp-megatron --tp 2 --dp 2 \
  --rl-steps 2 --save-interval 1 \
  --reshard-tp 4 --reshard-dp 1 --post-reshard-steps 1 \
  --auto-timing --no-sleep

# Compare against captured Real Miles GPU RL traces (perf_*.json + cw_*_rank0.json)
uv run ckpt-sim compare-real \
  --real-trace-dir ./real_rl_trace \
  --sim-json ./rl_report.json
```

## Meta-Operator Compute Substrate (`torch-meta-ops`)

`ckpt_meta_sim.meta_operator` integrates the standalone [`torch-meta-ops`](https://github.com/cklxx/torch-meta-ops) Meta-operator library (auto-discovered from installed packages, `TORCH_META_OPS_HOME`, or sibling `../torch-meta-ops`), executing unmodified PyTorch/Miles training stacks (e.g. `FSDPTrainRayActor`) on pure CPU with zero GPU VRAM via nested `FakeTensorMode`, `CudaToCpuFunctionMode`, `FakeScalarDispatchMode`, `FakeProcessGroup`, built-in GPU kernel meta shims (`flash_attn`, `liger_kernel`, `apex`, `transformer_engine`), header-only `safetensors` loading, and a bounded reusable DCP save staging ring (`--ring-mib`).

```bash
# Run full Miles pipeline with AgentX + KV/QueryCache + GDCP (or --trainer-mode native-meta-op)
uv run ckpt-sim miles-full \
  --target-root ./tmp-miles-full --engine gdcp-fsdp2 --model qwen3-4b \
  --tp 1 --dp 2 --num-rollout 2 --save-interval 1 --kv-backend posix

# Compare unmodified Miles FSDPTrainRayActor on GPU vs CPU Meta-operator with callwatch
uv run ckpt-sim align-miles \
  --hf-checkpoint /path/to/Qwen3-4B \
  --target-root ./tmp-align-miles \
  --world-size 2 --ring-mib 16 \
  --out-json ./align_miles.json
```
