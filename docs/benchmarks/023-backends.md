# 023 — Backend compatibility, selection and recovery

## Compatibility

`miqos engines` lists package files, expected sizes, declared capabilities
and scoped execution evidence. This command checks file attributes and
lengths without initializing engines or probing drivers. The selected
worker still holds and verifies every required DLL by SHA-256 before
loading, then checks exports and runtime compatibility.

All adapters use llama.cpp b13361 on Windows x64 with AVX2, FMA, the
release UCRT and OpenMP. GPU execution requires authorized GPU memory,
complete adapter discovery, a unique discrete PCI device and fresh worker
checks. GPU observations cover the RTX 4060 Laptop GPU. Desktop, AMD and
Intel GPU execution remain unvalidated.

| Backend | Additional requirements | Execution and evidence |
|---|---|---|
| CPU | Positive backend CPU score | Stories and OLMoE. F16, guarded mmap, explicit BF16 on the verified Stories fixture. Q8 keys with F16 values require compatible head width and further live coverage |
| Vulkan | System loader, Vulkan 1.2+, compute queue, 16-bit buffer storage and matching adapter identity | Stories and Qwen. Full or partial offload, copy loading, F16 and scoped Qwen2 Q8 keys with F16 values. MoE is planning only |
| CUDA | NVIDIA discrete adapter, CUDA 12.4-compatible system driver and matching PCI identity in the worker | Stories, Qwen and OLMoE. Full or partial offload, copy, guarded mmap, pageable staging and scoped full-offload Flash Attention |

Dense profiles cover compatible Llama, Qwen2 and Qwen3 GGUF layouts
with llama or gpt2 tokenizers. The tensor allowlist includes F32, F16,
BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K through Q6_K. This
allowlist defines the screening boundary. Real evidence covers specific
models and configurations. See [cache profiles](../kv-cache.md).

Static CPU and CUDA MoE require consent, F16 cache, an untied output and
verified placement. Packed Llama and Qwen2/3 MoE have synthetic coverage.
OLMoE has real execution and recorded quality failures. Compressed CUDA
cache requires consent, matching Qwen2 geometry on device 10de:28e0,
full offload, at most 4096 context and one sequence. Quantized values
require Flash Attention. Q4 keys remain probe-only. Large CUDA mmap
timing and cross-platform capability remain open. See
[019](019-moe-execution.md), [021](021-moe-validation.md) and
[022](022-memory.md).

## Package inventory and external engines

Package schema 1 exposes `packages()`, `package(Target)` and
`inspect_package` for the future dependency manager. Join the descriptor
to the planning registry by target, ID and revision. Descriptors specify
archive and DLL names, expected sizes and hashes, load order, hardware
requirements and license notes. See [package interface](../../include/packages.hpp)
and [catalog](../../src/packages.cpp).

| Backend | Archive bytes | Required DLL bytes | Planning reserves MiB host / local / shared |
|---|---:|---:|---|
| CPU | 30,597,316 | 7,817,728 | 256 / 0 / 0 |
| Vulkan | 30,597,316 | 15,601,152 | 384 / 384 / 128 |
| CUDA | 779,596,125 | 1,375,285,248 | 512 / 384 / 192 |

The CPU files are shared with the Vulkan package and can also be reused
from the CUDA directory. CUDA requires the engine and runtime archives.
Storage values exclude SDK headers, retained archives, drivers and
filesystem allocation overhead. The reserves are planning inputs.
The loader and catalog use the same pinned manifests. See
[base manifest](../../cmake/llama-b13361.sha256) and
[CUDA manifest](../../cmake/cuda-b13361.sha256).

Track the license and notices for each distributed file. The Vulkan
archive includes LICENSE-LLVM-OpenMP. Review the CUDA runtime terms and
the exact redistribution set during packaging.
[llama.cpp MIT license](https://github.com/ggml-org/llama.cpp),
[LLVM license](https://llvm.org/LICENSE.txt),
[CUDA 12.4 license](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html).

External profiles are recommendation-only. A trusted caller must provide
validated status, reviewed quality and license, a compatible pack and
complete costs, matching machine and workload identity, and at least
three matched timing observations with memory evidence. Research
entries cannot rank. The Strata test uses synthetic profiles with equal
validation to exercise timing preferences. No verified Strata profile
or comparative result ships with Miqos.

## Selection and recovery

Filter candidates by task, architecture, cache, quality, context and
fresh resource allowances. Rank by the selected objective using
estimates for startup, prefill, generation and memory. Startup estimates
use required DLL bytes as a proxy for verification work. Reserve a
candidate for each eligible API before testing loading variants.
Instant performs zero trial launches. Quick and Deep preserve the trial
limits, compatible history checks, payback gate and 5% separation rule.
See [optimizer methodology](../optimizer.md).

| Failure | Behavior |
|---|---|
| Missing or wrong-size dependencies, absent driver, unsupported architecture, incompatible cache or insufficient estimated memory | Exclude the affected candidate. Use a remaining eligible plan or report the constraint |
| Verified GPU module or device initialization fails before model loading | One eligible alternate API may be tried on automatic dense F16 requests. The worker signal covers selected initialization errors and access violations or illegal instructions during that phase. Fixed backend and GPU-only constraints still apply |
| Worker confirms a reduced GPU allowance before loading | Prefer fewer blocks on the same adapter. If unavailable, automatic dense F16 delivery can try CPU where permitted |
| Optional memory strategy becomes unavailable before loading | The measured configuration can fall back to its eligible copy incumbent under the same retry budget |
| Tampering, cache or placement mismatch, allocation failure during loading or inference, unclassified crash, cancellation or partial output | Stop the affected delivery |

Cross-API fallback preserves model, task, context, sequence count,
precision and equal or stronger validation. It uses a new worker and
fresh RAM, commit and GPU checks. Static MoE and compressed-cache
deliveries are ineligible for cross-API retry. The integration and
isolation tests cover synthetic failures. Live driver crashes were
outside this smoke protocol.

## Release smoke and outstanding measurements

One process per run on the Windows development laptop, AC power,
RTX 4060 Laptop GPU. Release revision d64b970, b13361, Stories15M Q4_0,
prompt “Once upon a time”, five input and eight output tokens, requested
context 128, batch/microbatch 128/128, F16, Flash Attention off. Limits
were 3072 MiB RAM and 1536 MiB GPU. Instant used no history. No warm-up
or filesystem cache control. All three runs produced the same visible
continuation and reported zero fallbacks.

| Request | Selected API | GPU blocks | Load ms | Worker first token ms | Generation tokens/s | Peak MiB working set / commit / dedicated / shared |
|---|---|---:|---:|---:|---:|---|
| Automatic | CPU | 0 | 16.9 | 27.5 | 2940.8 | 39.98 / 52.59 / 0 / 0 |
| GPU required | Vulkan | 1 | 93.2 | 1979.0 | 18.6 | 197.15 / 213.42 / 17.11 / 15.27 |
| CUDA required | CUDA | 6 | 19.6 | 77.1 | 1879.2 | 450.31 / 628.23 / 114.00 / 78.00 |

The GPU-required estimate ranked Vulkan first with a displayed first-token
band of 128–1024 ms. The Vulkan worker took 1979 ms measured from model
loading, about 1.93× the upper bound even before parent startup and
verification. Prefill alone took 1882 ms, which localizes the delay to
the first prompt phase. The data cannot isolate pipeline compilation or
establish typical ordering across runs. The CUDA check used a different
placement, and the smoke runs lack repeated samples. Retain the result
for the comprehensive 6F comparison.

The existing idle probe settled for one second per phase, then sampled
20 times at 200 ms intervals. Median working set was 6.58 MiB at entry
and 9.61 MiB after both passive and Windows discovery. Optional NVML
raised it to 31.21 MiB, a 21.60 MiB increase over Windows discovery and
1.21 MiB above the 30 MiB target. Sampled CPU use rounded to 0.0000%.
The probe measured process memory. Post-exit VRAM and broader startup
targets remain for 6E.

Raw smoke, inventory and idle logs are in `build/m6d4/023-*.log`.
Debug `finalD2-test.log` and Release `finalR-test.log` each record 48/48.
The earlier `finalD-test.log` retains the synthetic ranking fixture
failure before the evidence levels were corrected.

To reproduce the bounded commands with the existing local packages and
model, save output under fresh names to preserve these runs.

```powershell
$miqos = '.\build\m6d4\Release\miqos.exe'
$storyArgs = @('run','--details','--no-history','--optimize','instant','--task','completion','--context','128','--tokens','8','--ram-mib','3072','--gpu-mib','1536','--prompt','Once upon a time','build/stories15M-q4_0.gguf')
& $miqos engines
& $miqos @storyArgs
& $miqos @storyArgs --require-gpu
& $miqos @storyArgs --require-gpu --backend cuda
.\build\m6d4\Release\idle_benchmark.exe
```
