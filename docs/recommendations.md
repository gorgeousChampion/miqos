# Offline recommendations

After [building Miqos](../README.md#build-on-windows), pass one or more local GGUF files.
This example asks for a math assistant with room for a 2,048-token
conversation including its reply. Miqos can use more context if it fits.

```powershell
.\build\dev\Release\miqos.exe recommend --task math --context 2048 --prefer-context 4096 --ram-mib 8192 --gpu-mib 3500 --details ".\models\math.gguf"
```

The first plan is a starting point. Read the memory estimate, trade-offs,
confidence and dependency requirements before using it. Without a plan,
the command returns nonzero and explains the exclusions. A malformed file
is skipped with an input number. Other valid files can still compete.
The command never downloads, installs, launches or benchmarks an engine.
Local files cost zero additional download bytes. It does not scan folders.

## Controls

| Option | Meaning |
|---|---|
| `--task chat\|math\|code\|summary` | Defaults to chat. Requires matching labels. |
| `--ram-mib N`, `--gpu-mib N` | Absolute ceilings in MiB. Both default to zero. CPU planning needs RAM. GPU planning needs both. |
| `--reserve-ram-mib N`, `--reserve-gpu-mib N` | Additional headroom for other applications, on top of mode margins. |
| `--mode responsive\|balanced\|throughput` | Controls [safety margins](memory.md), CPU reservation and ranking. Balanced is the default. |
| `--reserve-cores N` | Leave at least this many physical cores free in the proposed thread count. No CPU affinity or enforcement. |
| `--context N`, `--prefer-context N` | Required tokens per conversation default to 2,048. Preferred length is optional. The maximum is 1,048,576. |
| `--sequences N` | Concurrent conversations from 1 to 64, default 1. |
| `--priority balanced\|quality\|speed` | Ranking preference. Balanced is the default. |
| `--min-bits N` | Minimum nominal precision of every stored weight encoding. No floor by default. This cannot guarantee task accuracy. |
| `--require-gpu` | Exclude CPU-only placements. |
| `--advanced` | Consider the legacy Q8-key, FP16-value profiles when eligible. |
| `--kv auto` or `--kv PAIR` | Allow experimental cache selection or require a pair. See [cache support](kv-cache.md). Offline planning does not attest an installed CUDA package. |
| `--validated-only` | Reject all experimental profiles. No validated entries ship yet. |
| `--details` | Show alternatives, excluded candidates, exact byte accounting, build, adapter, cache and placement. |

Supply 1–32 input files with at most 100,000 tensors combined.
A positive GPU cap enables a live Windows query. `--nvml` also requests
NVIDIA telemetry. Live queries can wake a GPU. With usable allowances,
the planner briefly creates a Vulkan instance through the system loader.
It requests no logical device or inference buffers and does no polling.
See [the measurements](benchmarks/007-planning.md) for process costs.

## Eligibility before ranking

1. The [GGUF reader](gguf.md) checks each directory. The planner needs a
   complete file or validated shard group, known recipe and encodings, quantization version 2 for
   compressed weights, tokenizer type and vocabulary, context and geometry.
   It rejects unsupported reader notes, missing fields, inconsistent shapes,
   unknown block tensors, incomplete expert groups and unsupported layouts.
   Placement covers conventional Llama and Qwen2/3 dense layouts, plus
   uniform Llama, OLMoE, Qwen2 MoE with a shared branch and Qwen3 MoE. Limits
   include 256 blocks, 65,536 embedding width, 1,024 heads, 1,024 elements
   per head, 1,048,576 feed-forward width and 1,024 experts. See the
   [MoE planning profile](moe.md) for required shapes and exclusions.
2. Local suitability is deliberately narrow. A name and a whole-word
   instruct or chat marker in the name or fine-tuning label are required.
   Math also needs math. Code needs code or coder. Chat and summary use
   general instruction models without those specialist markers. The initial
   license prefilter recognizes declared MIT and Apache-2.0 labels. Missing
   or other licenses require review. These declarations are untrusted.
   They provide no legal, provenance, tokenizer correctness or quality
   guarantee. No name is interpreted as a command or a path.
3. The [registry](../src/backends.cpp) describes experimental Windows x64
   CPU, Vulkan and CUDA profiles for llama.cpp b13361. All conservatively
   require AVX2 and FMA, a covered architecture, llama or gpt2 tokenizer
   and allowlisted tensor types. [Release assets](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13361)
   include a common Windows Vulkan archive with both backends. The
   verified archive is 30,597,316 bytes. Earlier reports used rounded
   release-page labels.
   The planner checks no installation. Use `miqos engines` for the
   [package inventory](benchmarks/023-backends.md). Additional driver
   cost remains unknown.
4. GPU placement requires complete adapter discovery and scoped compute
   evidence. The Windows probe checks Vulkan 1.2 or above, a compute queue,
   [16-bit buffer storage](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDevice16BitStorageFeatures.html),
   and a unique [Windows LUID and node](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html)
   with the same vendor and device IDs. Missing drivers, ambiguous matches
   or unsupported features exclude the affected path. This is a preliminary
   screen for the [Vulkan backend](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp).
   Shader dispatch, allocation limits and specific kernels remain untested.
   A discrete NVIDIA adapter with unique PCI identity and a system CUDA
   driver file enables experimental CUDA planning for dense and MoE
   inventories. MoE execution requires the separate opt-in [static worker](execution.md#controlled-static-moe).
5. A candidate must meet the required context, quality floor, thread
   reserve, evidence policy and each applicable [resource budget](memory.md).
   The CPU thread suggestion starts at physical cores. Balanced reserves
   one, responsive reserves a quarter rounded up and throughput reserves
   none. A single-core system retains its one worker unless explicitly
   reserved. The larger of mode and user reservations applies.

## What counts toward memory

The search includes CPU and each individual GPU separately. Budgets never
pool adapters. The required context is always tested. The preferred length
is clipped to training context and successively halved while above the
minimum. Each cache and placement is evaluated at those lengths.

- **Weights** use exact stored tensor bytes and cumulative block sizes.
  [Layer placement](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1855-L1879)
  considers each nonempty suffix of repeating blocks together with the
  output projection. Input embeddings stay on the CPU.
  A tied GPU output counts an extra copy. For eligible MoE layouts, sweep
  the number of initial blocks whose experts stay on the CPU. All expert
  weights remain resident. Active experts affect workspace. No SSD streaming
  or cross-GPU split is assumed.
- **Cache** uses K and V head widths, KV heads, layers and padded context
  per sequence. Include block scales and backend rotation storage.
  Compare host-only cache with cache following the offloaded blocks when
  eligible. See [the derivation and capability matrix](kv-cache.md).
  Use the estimate-only execution path for installed-package-aware
  capacity planning and private commit limits.
- **Working buffers** are planning assumptions for microbatches of at most
  128 tokens. Scratch uses four bytes times microbatch times the sum of
  attention heads times padded tokens, eight embedding widths and three
  feed-forward widths. MoE adds active expert widths to the feed-forward
  width. Charge scratch on each computing side. Host buffers include one
  largest tensor, one FP32 vocabulary output per sequence, 64 MiB fixed
  and 4 MiB per thread. GPU buffers add 128 MiB.
- **Runtime assumptions** add three times the GGUF data offset on the
  host, plus 256 MiB for CPU or 384 MiB each for host and GPU on Vulkan.
  Vulkan staging adds 128 MiB. CUDA reserves 512 MiB on the host and
  384 MiB on device, plus 1/32 of GPU weights rounded to MiB for allocator
  slack. Its non-local allowance includes 192 MiB plus scratch and logits
  rounded to 16 MiB. This assumes pageable CPU weights via b13361
  `no_host`. On integrated graphics all local GPU bytes
  count once against RAM. On discrete GPUs staging counts against RAM,
  the GPU cap and the non-local segment. Arithmetic is checked for overflow.
  Missing runtime assumptions disable the backend.

These figures are provisional planning allowances. Engine mappings,
temporary copies, allocator fragmentation and real kernel workspaces may
differ. A measured peak can only increase the corresponding requirement.
A plan estimates fit in the querying process. The [execution adapter](execution.md)
locks the input and checks fresh budgets in the engine process through
`Resources::fits_in_engine` before loading. It additionally checks private
commit and only accepts the subset of profiles it can translate safely.

## Ranking and evidence

The [C++ API](../include/recommend.hpp) returns candidates, exclusions,
and counts. The standard search retains the best feasible plan for each
model, backend and adapter. A separate comparator ranks these and any
eligible external profiles. No throughput is inferred from GPU model,
clock rate or file size.

- Quality prioritizes the standard cache, minimum weight precision and
  stored element count. These are proxies. They can misrank unrelated
  architectures. Balanced considers those proxies after context. Speed
  gives placement more influence than precision beyond the hard floor.
- Evidence favors validated support and then matched measurements.
  With measurements, responsive uses median first-token time and other
  modes use median completion time. Responsive also favors plans using at
  most 80% of every allowance. Balanced and quality prefer standard cache
  before longer context.
- Further ties favor more weight bytes on the GPU as a fraction of
  resident weights (active byte share for MoE), cache near the blocks, less cache compression, lower
  maximum budget utilization, smaller downloads and stable identity.
  GPU placement is a heuristic. Integrated graphics or transfers can
  invalidate it. Experimental means explicit but incomplete evidence.
  Unknown and unsupported combinations cannot win.

Trusted callers can register other builds, techniques and exact
`ExternalProfile` records. The Strata entry refers to
[Strata's documented model families](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md).
Its family-specific layouts require independent cost and compatibility
evidence. No built-in pack is authorized. A caller supplies the reviewed
license, pack revision, task, engine build, target machine and workload,
precision, placement, cache, costs, download bytes, reviewed quality,
validated status and at least three matched observations. Research entries
and unverified packs cannot win. The same
resource and preference checks apply. This interface is in-process only.
There is no automatic external discovery or import of untrusted profiles.

Calibration needs trusted nonempty model, machine including driver, and
workload revisions. The key also binds backend build, task, device,
technique, cache, context, concurrency, threads, output and layer placement.
The key also distinguishes platform, AC state, CPU limits, GPU deployment,
reported memory bandwidth and enforced GPU power limit. Only matching
records with a source, three or more trials, consistent
positive median times and applicable peaks participate. The caller must
ensure comparable prompts, output length, quality and meaningful separation
from measurement noise. The CLI has no calibration database. Tests use
synthetic calibration records. Manual [execution measurements](benchmarks/008-execution.md)
are separate from ranking. Automatic calibration remains future work.
