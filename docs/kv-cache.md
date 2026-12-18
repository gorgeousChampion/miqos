# KV cache and context planning

Miqos uses FP16 keys and values by default. Allow experimental compression
with `--kv auto`, or require one pair with `--kv f16`, `--kv bf16`,
`--kv q8-f16`, `--kv q8` or `--kv q8-q4`. The order is key then value.
`--priority quality` keeps FP16 and rejects an explicit experimental pair.
`--validated-only` also excludes experimental profiles. Legacy `--advanced`
still covers the previous Q8-key CPU and Qwen2 Vulkan profiles. BF16 uses
the same space as FP16 and requires an explicit choice. See
[benchmark 017](benchmarks/017-kv.md) for the measured quality limits.

Cache and weight placement share a memory budget. The optimizer may keep
FP16 in RAM with GPU weights, split FP16 by layer, or use an eligible
compressed pair. Quantized values require Flash Attention. The new CUDA
profiles require full offload. A known pre-load allowance reduction may
permit one retry with the same backend, adapter, context and cache
precision. A compressed configuration without a verified lower placement
ends that request.

## Capability matrix

| Cache or technique | Installed b13361 evidence | Miqos availability |
|---|---|---|
| FP16/FP16 | CPU, discrete Vulkan and CUDA. Host cache or cache following blocks. Flash previously verified on full CUDA device KV. | Default. Optional Flash tuning on full CUDA device KV. |
| BF16/BF16 | Stories CPU and full Qwen CUDA. Same size as FP16. | Explicit, experimental. |
| Q8_0/FP16 | Full Qwen CUDA and earlier Qwen Vulkan. CPU planner requires compatible head width. Stories has 48-wide heads and is excluded. | Experimental. CPU needs live model coverage. Vulkan evidence is in [008](benchmarks/008-execution.md). |
| Q8_0/Q8_0 and Q8_0/Q4_0 | Full Qwen CUDA with Flash. | Experimental on NVIDIA device 10de:28e0 and matching Qwen2 geometry up to 4,096, one sequence. |
| Q4_0/Q4_0 | Full Qwen CUDA allocates and decodes with Flash. Quality failed. | Benchmark probe only. |
| F32, F8_E4M3, Q4_1, Q5_0, Q5_1 and IQ4_NL | Listed by the upstream b13361 parser. Local kernel coverage unverified. | Unavailable. |
| Quantized values without Flash | Pinned C API rejects explicit Flash-off with quantized V. | Unsupported. |
| Other mixed pairs, partial compressed CUDA, host Flash cache with GPU weights, compressed CPU/Vulkan values | Configuration-specific kernel coverage unverified. | Unavailable. |
| TurboQuant | No compatible type in the pinned engine. | Experimental third-party implementations only. |
| KIVI, attention sinks and retrieval-based eviction | Published techniques with research implementations. | Unavailable. |

The new CUDA profiles are scoped to 28 layers, 28 query heads, four KV
heads and 128-wide K/V heads on the tested device. Each worker verifies
module hashes and PCI identity, checks block sizes against loaded DLLs
and verifies the reported K/V types and required Flash setting. The
offline Vulkan probe establishes basic compute capability. Newer official
v1.2.0 and b13435 list the same parser choices. Their kernel combinations
remain unverified locally.
[Installed API checks](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-context.cpp#L4385-L4414) · [v1.2.0 parser](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/common/arg.cpp#L261-L272) · [b13435 parser](https://github.com/ggml-org/llama.cpp/blob/b13435/common/arg.cpp#L261-L272)

Flash Attention reduces attention I/O through tiling. KV quantization
changes the numerical representation of the stored tensors. KIVI uses
per-channel keys and per-token values with a residual region. The mixture
of ggml row encodings in Miqos implements its own form of asymmetry.
[FlashAttention](https://arxiv.org/abs/2205.14135) · [KIVI](https://arxiv.org/abs/2402.02750)

## Dense storage derivation

Let `L` be the number of layers, `H` the number of query heads and `G` the
number of KV heads. Require positive values and `H % G == 0`. `G = H` is
multi-head attention. `1 < G < H` is grouped-query attention and `G = 1`
is multi-query attention. Use the declared K and V head widths `Dk` and
`Dv`. When absent, derive them from embedding width divided by `H` only
when it divides evenly and the weight shapes agree.

For `T` tokens per sequence and `S` sequences, b13361 dense separate
streams use `C = 256 × ceil(T / 256) × S` cells. Given block width `B` and
encoded bytes `E`, a head row is `R = (D / B) × E`. Head widths must
divide by the chosen block width. FP16 and BF16 use `(B,E) = (1,2)`.
Q8_0 uses `(32,34)` with 32 payload bytes and a two-byte scale. Q4_0 uses
`(32,18)` with 16 packed bytes and a two-byte scale. Cell padding aligns
each dense tensor to 256 bytes. Runtime and allocator overhead have
separate reserves.

```text
K per layer = C × G × Rk
V per layer = C × G × Rv
KV payload  = L × C × G × (Rk + Rv)
GPU payload = Lgpu_cache × C × G × (Rk + Rv)
RAM payload = (L - Lgpu_cache) × C × G × (Rk + Rv)
```

Host cache uses `Lgpu_cache = 0`. With cache following blocks,
`Lgpu_cache` equals the number of offloaded attention layers. The output
projection has weights and no KV. A quantized head width divisible by
64 triggers a b13361 rotation. Charge an FP32 square matrix for each
rotated K and V tensor per layer. K uses the largest power of two dividing
`Dk`. V uses side 64. Matrices follow the cache, and the host keeps one
table at each power of two from 64 through the larger head width.
[Pinned allocator](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-kv-cache.cpp#L215-L373)

- **Qwen 4K, Q8/Q4.** `L=28, H=28, G=4, Dk=Dv=128, S=1`. K uses
  136 bytes per head per cell and V uses 72. Payload is
  `28 × 4096 × 4 × 208 = 95,420,416` bytes (91 MiB). FP16 uses 224 MiB.
  Rotation adds `28 × 4 × (128² + 64²)` bytes (2.1875 MiB) and 80 KiB
  of host tables.
- **Stories 128, FP16 or BF16.** The request rounds to 256 cells.
  `L=6, H=G=6, Dk=Dv=48` gives `6 × 256 × 6 × 192 = 1,769,472`
  bytes (1.6875 MiB). The 48-wide heads fail the quantization block rule.
- **Synthetic MQA.** Three layers, eight query heads, one KV head, widths
  64 and 32, and 257 tokens for each of two separate sequences. Q8 keys
  and FP16 values use `1024 × 3 × (68 + 64) = 405,504` payload bytes.
  Concurrency is a planning calculation. Execution supports one sequence.

The planner checks integer overflow and weight shapes. Sliding-window
and mixed global/windowed layers require separate capacity models that
account for window, batch and reuse behavior. Latent KV, shared cache,
recurrent state and unmodeled per-layer geometry are also excluded from
dense estimates. Compatible offline MoE plans use ordinary attention
storage. The worker excludes MoE. No positional scaling is applied.
[Pinned memory selection](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L2865-L3225)

## Capacity and long prompts

```powershell
.\build\m6d1\Release\miqos.exe run --capacity --task math --context 2048 --prefer-context 4096 --tokens 32 --ram-mib 8192 --gpu-mib 7000 --backend cuda --require-gpu --kv auto --details $model
.\build\m6d1\Release\miqos.exe run --task math --context 4096 --tokens 32 --ram-mib 8192 --gpu-mib 7000 --backend cuda --require-gpu --kv q8-q4 --prompt-file .\prompt.txt $model
```

The first command estimates the maximum per eligible cache under the
request and live budgets, without loading model tensors. Context includes
the reply. The model's declared length caps the search. The adapter
policy ceiling is 1,048,576 tokens, with a narrower 4K evidence ceiling
for the new CUDA pairs. Feasibility includes weights, working buffers,
OS margins, requested reserves, shared GPU usage and Windows private
commit. The worker checks resource pressure independently. Tokenization
enforces the requested prompt and reply limit even when the backend
rounds up cache storage.

The authorized models declare 128 tokens for Stories and 4,096 for Qwen.
Both ran at their declared context lengths. The 4K retrieval results
apply to the measured tasks. Synthetic tests cover 4K, 8K, 16K, 32K, 64K
and 128K memory planning. Physical allocation, speed and retrieval above
4K remain unverified. [RULER](https://arxiv.org/abs/2404.06654)

`--prompt-file` accepts a local UTF-8 file up to 1 MiB, optionally with a
BOM. Use one prompt source. Bytes travel in the worker's private mapping.
The file size limit and token limit both apply.

## TurboQuant feasibility

TurboQuant uses rotation and quantization. The paper also describes a
residual correction for attention dot products. Its results at 2.5 and
3.5 bits per channel depend on the model and algorithm evaluated. The
installed ggml cache rotations are part of its own encoding scheme.
[TurboQuant paper](https://arxiv.org/abs/2504.19874)

TheTom's MIT-licensed fork publishes Windows x64 CUDA 12.4 packages.
The reviewed tqp-v0.4.0 release reports RTX 5090 CUDA and RX 9070 XT Vulkan
checks and lists Linux Vulkan assets. Windows NVIDIA Vulkan and the RTX
4060 laptop still need direct verification. Turbo2, turbo3 and turbo4 use
34, 50 and 66 bytes per 128 values. Their theoretical FP16 row ratios are
7.53×, 5.12× and 3.88× before padding and runtime overhead. The fork
documents version-specific Flash pair limits, MLA shared K/V, degradation
on attention-sink models and GQA cases requiring higher-precision keys.
The release demonstrates selected CUDA streaming and Vulkan correctness
checks. Matched Windows RTX 4060 throughput and quality are unmeasured.
[Fork format and kernel notes](https://github.com/TheTom/llama-cpp-turboquant/blob/feature/turboquant-kv-cache/docs/KV-cache-quantization.md) · [tqp-v0.4.0 release](https://github.com/TheTom/llama-cpp-turboquant/releases/tag/tqp-v0.4.0)

vLLM's Apache-2.0 TurboQuant presets report 2.6× to 4.9× storage
savings and perplexity increases from 1.17% to 20.59% in its tests.
It adds Python, PyTorch and GPU kernel dependencies. The official
GPU runtime targets Linux. Windows requires WSL or a community port.
[vLLM TurboQuant](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/turboquant/) · [Installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)

Miqos retains the pinned engine. The pair and backend profiles give a
future adapter a place to declare compatibility. That adapter would need
approval for assets, an isolated and hashed ABI, model and kernel checks,
allocation and quality validation, and runtime license review. Enum 43
means turbo2 in the fork and F8_E4M3 in b13361. MIT and Apache-2.0
distribution require appropriate notices, and bundled runtimes carry their
own terms. Miqos still needs its own license choice before distribution.
