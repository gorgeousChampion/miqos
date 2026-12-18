# 019 — Controlled static MoE inference

6D.2B, 18 December 2026. Worker at `4d22277` with FP16 confirmation
and benchmark runner at `bd1b4b3`. Release and Debug each passed 39/39
tests. Synthetic CPU execution covers OLMoE, Llama, Qwen2 MoE and Qwen3
MoE. Synthetic CUDA checks confirmed a routed expert prefix, conventional
partial offload and Qwen2 shared branches on device while routed experts
were on CPU. Simulated worker tests cover cancellation, cleanup and
pre-load retry restrictions. The sealed runner tests cover interruption,
resumption and evidence integrity.

## Model and environment

Only the approved `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` was acquired.
The complete resumed file measured 4,213,513,024 bytes and matched
SHA-256 `3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe`.
The Apache-2.0 GGUF has 6.919B stored elements, 16 blocks and 64 routed
experts per block with 8 selected per token. It uses full-width Q and K
norms and a 1024-wide expert FFN. Its 195 tensors use F32, Q4_K and Q6_K.
See the [published file record](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/blob/main/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf)
and [upstream configuration](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/blob/main/config.json).

Qwen3-30B-A3B-Instruct-2507 Q2_K remains a later Apache-2.0 candidate.
The published file is about 10.91 GB. The 6D.2A synthetic Qwen3 Q2
profile required greater RAM, GPU and private commit headroom than the
current authorization. The uniform Qwen3 MoE signature has synthetic
coverage. Real Qwen3 allocations, quality and hardware fit remain
unverified. See [the conversion listing](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF)
and [018 feasibility](018-moe.md).

Windows 11, Core i9-14900HX, RTX 4060 Laptop GPU, pinned llama.cpp b13361
on AC. Single cold trial per arm, no warm-up, 512 context, 8 threads,
128-token batch and microbatch, FP16 KV, Flash Attention off and one
sequence. Each arm ran the same 36-token synthetic retrieval prompt and
greedily generated 24 tokens, so there is no sampling seed variation.
Available RAM before launch ranged from 7056 to 7371 MiB. Authorization
was 7168 MiB RAM and up to 5632 MiB GPU. The worker applied live
allowances and reserves inside its bounded process.

## Placement and throughput

G is the effective number of GPU transformer blocks, excluding the output.
N is the number of initial blocks with CPU routed experts, including any
CPU blocks. A suffix with G=16 includes the output on GPU. Embeddings
are on CPU. All seven trials reported exact CPU and CUDA0 buffer
placement across all 195 tensors. The requested and observed GPU block
counts matched and there were no unplanned fallbacks. A separate
exact full-GPU request at 2048 MiB failed preflight before loading.

| Trial | GPU cap MiB | G / N | CPU / GPU routed tensors | CPU / GPU KV MiB | Load ms | Worker first token ms | Prompt tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full GPU | 5632 | 16 / 0 | 0 / 48 | 0 / 64 | 1027 | 3951 | 160.1 | 212.3 |
| CPU expert prefix | 5632 | 16 / 8 | 24 / 24 | 0 / 64 | 1799 | 3247 | 120.3 | 87.1 |
| Conventional partial | 5632 | 8 / 8 | 24 / 24 | 32 / 32 | 2578 | 4013 | 110.3 | 68.1 |
| All routed experts on CPU | 5632 | 16 / 16 | 48 / 0 | 0 / 64 | 2674 | 4186 | 92.7 | 52.2 |
| Restricted GPU | 3500 | 16 / 6 | 18 / 30 | 0 / 64 | 1281 | 3209 | 121.1 | 99.9 |
| Restricted GPU | 2048 | 16 / 12 | 36 / 12 | 64 / 0 | 2328 | 3763 | 119.8 | 47.8 |
| CPU reference | 0 | 0 / 16 | 48 / 0 | 64 / 0 | 1657 | 2070 | 185.1 | 43.6 |

First-token times include worker verification, startup and load. They
exclude parent planning and time before worker entry. Each cold trial
includes a separate teacher-forced quality replay after generation.
All used copied weights. The `2048` and `3500` trials demonstrate
operation under restricted authorization on a GPU that can hold the
model's full offload.

With 24 routed tensors on CPU in both trials, the static prefix decoded
at 87.1 tok/s versus 68.1 tok/s for conventional partial placement. It
kept eight additional attention blocks and their KV on GPU. With all
experts on CPU, generation slowed to 52.2 tok/s. The 2048 MiB trial also
used host KV and slowed to 47.8 tok/s. These measurements combine routing,
compute, KV and synchronization costs. The worker has no per-transfer
trace to isolate them. Temperatures reached 47–54 C. Recorded enforced
power limits varied from 55 to 80 W among CUDA trials, so these results
are directional single samples.

## Memory

Columns use MiB and round independently. Steady values average samples
during generation. Delta compares observed peak against the corresponding
planner envelope in host, local and shared order. Private commit can
include graphics backing. Shared segment usage may overlap the CPU
working set.

| Trial | Peak WS / commit / local / shared | Steady WS / commit / local / shared | Peak delta WS / local / shared | Min available RAM | Process faults |
|---|---:|---:|---:|---:|---:|
| Full GPU | 860 / 5097 / 4166 / 86 | 853 / 5090 / 4164 / 86 | +86 / -521 / -138 | 6171 | 322,143 |
| CPU expert prefix | 2734 / 5113 / 2306 / 96 | 2726 / 5106 / 2304 / 96 | +75 / -463 / -128 | 4341 | 830,814 |
| Conventional partial | 2846 / 5119 / 2198 / 98 | 2839 / 5112 / 2196 / 98 | +76 / -458 / -126 | 4344 | 873,650 |
| All experts on CPU | 4591 / 5111 / 444 / 96 | 4584 / 5105 / 444 / 96 | +72 / -407 / -128 | 2658 | 1,336,903 |
| Restricted 3500 | 2269 / 5115 / 2772 / 96 | 2260 / 5108 / 2770 / 96 | +74 / -477 / -128 | 4975 | 686,511 |
| Restricted 2048 | 3490 / 4892 / 1338 / 96 | 3482 / 4885 / 1338 / 96 | -130 / -442 / -128 | 3699 | 1,030,560 |
| CPU reference | 4128 / 4171 / 0 / 0 | 4128 / 4171 / 0 / 0 | -440 / 0 / 0 | 3169 | 1,060,720 |

Logged model buffers summed to about 4016.62 MiB. Per-pool audited weight
bytes matched the tensor plan and each KV split matched the estimator.
Total process working set exceeded the host envelope by up to 86 MiB
with CUDA. Observed local and shared usage stayed below their estimates.
The live guard checked the working set and GPU segments against the
authorized allowances throughout, independent of the predicted values.
These discrepancies matter near the cap and require broader measurements
before tuning the reserves. PageFaultCount combines soft and hard page
faults. It cannot identify disk paging or prove pressure-free residency.

## Quality

Full GPU and 2048 MiB returned the requested code 3719 and produced the
same greedy token sequence. The other five returned a different first
number. Those outcomes fail the retrieval check even though execution
and placement passed. Suffix perplexity uses the same last 16 prompt
labels. Jensen–Shannon divergence measures the final distribution
coarsened into 256 token-ID buckets and uses the full-GPU arm as reference.

| Trial | First number correct | Same greedy sequence | Suffix perplexity | JS divergence in nats |
|---|---|---|---:|---:|
| Full GPU | Yes | Reference | 19.8631 | 0 |
| CPU expert prefix | No | No | 20.4800 | 0.021729 |
| Conventional partial | No | No | 21.3252 | 0.040373 |
| All experts on CPU | No | No | 20.9294 | 0.013407 |
| Restricted 3500 | No | No | 20.6921 | 0.009828 |
| Restricted 2048 | Yes | Yes | 20.4618 | 0.075028 |
| CPU reference | No | No | 21.5373 | 0.040809 |

This raw completion prompt covers one retrieval task. It does not
identify the cause of the differences or establish a general accuracy
ranking. Static placement remains opt-in. Numerical parity and workload
quality are open gates for automatic tuning.

## Standalone runs

From the repository root with the pinned engine packages and Release
probe built, use the following commands with independently authorized caps.
The existing smoke run labels select sealed records. A new run label
starts a new experiment. The matrix runs full GPU, a CPU expert prefix,
conventional partial offload, restricted GPU and all CPU experts each
round, reversing order on even rounds. CPU has a separate suite.

```powershell
$model = '.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
.\scripts\benchmark.ps1 -Suite moe -Run olmoe-smoke019 -Model $model -RamMiB 7168 -GpuMiB 5632 -RestrictedMiB 2048 -Rounds 3 -MaxNew 5
.\scripts\benchmark.ps1 -Suite moe-restricted -Run olmoe-smoke3500 -Model $model -RamMiB 7168 -GpuMiB 5632 -RestrictedMiB 3500 -Rounds 3 -MaxNew 2
.\scripts\benchmark.ps1 -Suite moe-cpu -Run olmoe-smokeCPU -Model $model -RamMiB 7168 -Rounds 3 -MaxNew 2
.\scripts\benchmark.ps1 -Suite moe -Run olmoe-smoke019 -Summary
```

Ctrl+C ends the active trial and preserves its partial record. The same
command resumes at an uncompleted trial after validating model, probe,
hardware, caps and script identity. Startup keeps at most the requested
number of new trials. The runner seals each result and stops on an
execution failure or unstable conditions, preserving previous records.
`summary.json` retains median, minimum and maximum statistics. Raw logs,
process-tree memory samples and protocol records are in
`build/m6d2b/runs/<run>/<suite>/`. Retain the original Release executable
and script revision to resume the same protocol. A failed retrieval
check stays in the quality report and does not erase its execution result.
