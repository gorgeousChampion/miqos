# MoE inspection and heterogeneous placement

Milestone 6D.2A covers offline inspection and experimental planning.
6D.2B adds opt-in static execution on CPU or one discrete CUDA device
for compatible single-file models. See [018](benchmarks/018-moe.md) for
synthetic planning and [019](benchmarks/019-moe-execution.md) for real
OLMoE validation and quality limits.

```powershell
$exe = '.\build\m6d2a\Release\miqos.exe'
& $exe inspect .\model.gguf
$parts = @('.\model-00001-of-00002.gguf', '.\model-00002-of-00002.gguf')
& $exe inspect --shards @parts
# Use only your own authorized caps. Omit --shards for a single file.
& $exe recommend --shards --details --task chat --context 4096 --ram-mib $ramMiB --gpu-mib $gpuMiB @parts
```

## Reading an inventory

The [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#standardized-key-value-pairs)
defines expert counts and tensor conventions. The pinned [metadata keys](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-arch.cpp#L234-L255)
and [tensor map](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-arch.cpp#L539-L581)
are more specific. The [reader](../src/gguf.cpp) keeps declared counts
separate from name-based byte counts. It reads directories only.

* `expert_count` E is the routed pool per sparse block. `expert_used_count`
  k is the selected subset per token. A dense attention sublayer still
  runs in a sparse block. A dense FFN block has no top-k selection.
  Shared projections run in addition to the selected experts. A wide
  shared branch does not establish how many logical experts it represents.
* Each block reports packed, individual, shared, router, attention,
  dense FFN/norm and other bytes. The router `ffn_gate_inp` scores experts.
  A routed `ffn_gate_exps` projection is part of their FFNs. Shared
  `*_shexp` includes its input gate. Embedding, output plus final norm
  and unclassified global tensors are counted separately.
* For conventional three-projection packing the up and gate shapes are
  `[D,F,E]` and down is `[F,D,E]` in GGML order. D is hidden width,
  F is expert width. The router is `[D,E]`. Third-axis size and individual
  numeric IDs are checked against E when known. The reader recognizes
  indexed names such as `blk.1.ffn_up_exp.7.weight` and `blk.1.ffn_up.7.weight`.
  A packed or individual byte count alone cannot prove a complete model.
  Individual, fused and unrecognized variants have no placement profile.
* A single shard stays partial. `--shards` accepts one explicitly ordered
  group of 2–32 standard `-00001-of-00002.gguf` style paths in the same
  directory. The first part carries model metadata and may have no tensors.
  The rest can omit model fields. Repeated keys must match serialized
  values including arrays, except the changing zero-based `split.no`.
  Require a consistent version, alignment, count, complete tensor total,
  unique indices and names. Validate each local extent. Preserve shard IDs
  and data starts. Sum directory extents for the host allowance. Bounds
  include 100,000 tensors and 128 MiB combined directory. This strict
  subset can reject legitimate alternative packaging. Matching names,
  headers and shapes cannot detect swapped or damaged payloads with
  identical directories. There is no automatic sibling discovery.

## Architecture boundaries

The [b13361 registry](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-arch.cpp)
recognizes the following families. Recognition alone gives no device or
conversion guarantee. Miqos requires compatible scalar metadata, tokenizer,
task and license labels, supported row encodings and a complete set of
expected dimensions in every block. Unknown tensors fail planning.

| Representative model | Routing and attention | Miqos scope |
|---|---|---|
| [OLMoE-1B-7B-0924-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/blob/main/config.json) | 16 blocks, 8 of 64, 16 query and KV heads, full-width Q/K norms | Uniform `olmoe` with declared FFN width. Single-file CPU and CUDA smoke verified for one Q4_K_M conversion |
| [Mixtral 8x7B](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json) | 32 blocks, 2 of 8 experts, GQA with 32 query and 8 KV heads | Uniform `llama` packed profile. Use declared FFN width if expert width is absent and shapes agree |
| [Qwen1.5 MoE](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B-Chat/blob/main/config.json) | 24 blocks, 4 of 60 plus one shared branch, 16 query and KV heads | `qwen2moe` requires explicit routed and shared widths, shared gate and three projections, Q/K/V biases. Separate license gate |
| [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json) | 48 blocks, 8 of 128, 32 query and 4 KV heads, 128-wide heads | Uniform `qwen3moe` with explicit expert width and Q/K norms. Later checkpoints must pass the same signature |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 8 of 256 plus one shared, three DeltaNet blocks per gated attention block | Inventory only. Needs recurrent state and attention-specific accounting |
| [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | 15.7B total, 2.4B active, one dense then 26 sparse blocks with 6 of 64 plus two shared. [MLA geometry](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/config.json) has rank 512 and 64 positional dimensions | Inventory only. A dense KV formula could misprice the latent representation. Grouped routing, mixed blocks and MLA need dedicated models |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) | 4 of 32, 24 blocks, alternating full and 128-token sliding attention | Inventory only. Requires window policy, expert bias/packing and kernel validation |

The [Qwen2 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen2moe.cpp)
and [Qwen3 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3moe.cpp)
upstream builders provide additional shape references. These moving sources
do not establish installed-binary behavior. Miqos declines inferred Qwen
expert widths and per-layer arrays. Model cards can count entire embedding
tables as active. The per-token work proxy below reads one embedding row.

## Pinned backend and adapter boundary

The installed CPU/Vulkan and CUDA packages both have `llama.dll` SHA-256
`18DA9CE6040185473A7C13A91313BBFA5AA94E399E12C97C46657B765B33AD51`.
Read-only export checks found `llama_model_default_params`,
`llama_max_tensor_buft_overrides`, `llama_model_load_from_splits`,
`llama_supports_mmap`, `llama_supports_mlock` and the `ggml-base.dll`
export `ggml_backend_cpu_buffer_type`. No live calls or expert kernels
were needed. [C API](https://github.com/ggml-org/llama.cpp/blob/b13361/include/llama.h#L327-L416)
fields are version-specific. The build still checks the SDK and loads
verified packages lazily.

| Control | b13361 behavior | Miqos |
|---|---|---|
| GPU layers | [Suffix](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1855-L1879) of blocks plus output via `n_gpu_layers` | CPU or one device with G blocks and output, so G+1 on GPU. Input embeddings on host |
| `--override-tensor`, `--cpu-moe`, `--n-cpu-moe N` | [Parser](https://github.com/ggml-org/llama.cpp/blob/b13361/common/arg.cpp#L2633-L2654) and [helper](https://github.com/ggml-org/llama.cpp/blob/b13361/common/common.h#L1181-L1198) create regex/CPU buffer overrides for all routed projections or blocks 0 through N−1 | Static placement descriptors for covered packed projections. Shared and router tensors follow block placement. No arbitrary expert slices |
| `tensor_buft_overrides` | [Null-terminated array](https://github.com/ggml-org/llama.cpp/blob/b13361/common/common.cpp#L1592-L1597) and [first matching regex](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model-loader.cpp#L1285-L1320). CPU placement can select a compatible buffer | `static_placement` produces anchored, fixed patterns for the overlapping GPU blocks. The worker checks override limits, owns strings and sentinel, binds verified handles and checks actual weight buffers |
| `main_gpu`, `split_mode`, `tensor_split` | [Modes](https://github.com/ggml-org/llama.cpp/blob/b13361/include/llama.h#L202-L224) include single GPU, layer, row and tensor splits. Relative device proportions cannot select individual packed experts | Single-device scenario only, no pooling GPUs |
| Mapping, locking, lazy loading | Load modes expose mmap, mlock, combined and direct I/O choices. Exports cannot establish permission or physical residency | Copy scenario follows the existing worker with load mode NONE, lazy OFF and CUDA `no_host`. Mapping comparison only. No locking, fault-driven fit or lazy weight credit |
| Split files | Separate model-load entry point for split lists | No worker binding. The existing worker locks one file |
| `--moe-cache-mib` | [Experimental context fields](https://github.com/ggml-org/llama.cpp/blob/b13361/include/llama.h#L410-L411) set device bytes and CPU share of misses. [Common translation](https://github.com/ggml-org/llama.cpp/blob/b13361/common/common.cpp#L1651-L1652) is separate from tensor placement | Disabled. Residency, eviction, Windows backend support, fallback and quality remain unverified. No dynamic expert management in Miqos |

A positive authorized GPU budget triggers the existing Vulkan screen.
For an all-MoE inventory the CLI also considers a discrete NVIDIA adapter
with PCI identity and system CUDA driver file. This is preliminary evidence.
CUDA MoE uses FP16 cache only. CPU Q8_0/F16 is an opt-in planning scenario.
Vulkan compressed pairs require matching feature evidence where applicable.
The explicit execution adapter requires FP16 KV for MoE. CPU, CUDA
partial offload and static expert prefixes have real OLMoE evidence.
Other models and quality parity require separate validation.

## Placement and memory equations

[Placement](../src/placement.cpp) uses checked integer bytes. For tensor
dimensions `d0...dn`, block length B and encoded block bytes S, require
`d0 % B = 0` and charge `(d0/B) × S × product(d1...dn)`. Sum tensors using
their own encodings. Directory and allocation padding are separate costs.
For example Q4_K uses 144 bytes per 256 elements including scales. With
D=256, F=512, E=4 and k=2, three packed matrices occupy
`3 × 512 × 4 × 144 = 884736` bytes. Selected slices read 442368 bytes.
A full FP32 router adds `256 × 4 × 4 = 4096` bytes to both figures.
Changing k cannot shrink stored weights.

Let P and R be prefix sums of all block and routed projection bytes.
For L blocks, G offloaded blocks, H=L−G and CPU expert prefix N in [H,L],
device block bytes are `P[L]−P[H]−(R[N]−R[H])`. Add output and final norm
on GPU when G>0. Subtract moved tensors from host inventory. If tied,
retain the embedding on host and budget a separate device output copy.
For G=2, L=4, N=3 only block 2 needs an override, and block 3 keeps its
routed projections on GPU. The search sweeps G, N, context and eligible
KV placement/format jointly. With no override support N=H. CPU uses
G=0 and N=L. No load or routing cache replaces full weight residency.

Dense FP16 KV for one sequence is `2 × L × KVheads × (dk+dv) × padded_context`.
The 48-block Qwen3 example uses `2 × 48 × 4 × 256 × 4096 = 192 MiB`.
See [cache storage](kv-cache.md) for row formats and padding and
[working memory](recommendations.md#eligibility-before-ranking) for
buffers, allocator slack and engine reserves. MoE scratch uses
`max(dense width, shared width) + k × F` for the FFN term. Both computing
sides reserve scratch for split FFNs.

On discrete graphics, private host-side estimates A, dedicated local B
and potentially pinned non-local staging S require physical RAM A+S,
GPU allowance B+S and a non-local allowance of at least S. The staging
pages exist once. On UMA, staging is already inside B and A+B consumes
RAM. The copy commit envelope is A+B+S including possible WDDM backing.
An optional commit limit excludes candidates independently. Generic
recommendations warn if that envelope would breach the current worker's
RAM cap. Available system commit still requires a live check.
A hypothetical whole-file mapping reserves virtual file length. If all
CPU weights are file-backed, subtract those bytes once from private
commit, retaining the same physical requirement. Page granularity,
driver copies, pinning and OS working set are uncertain. No extra
pagefile or cache-hit capacity is assumed.

## Work model and uncertainty

For each pool, sum always-used block weights, shared branches, router,
one input row where applicable and the full classifier, then add
`(routed bytes / E) × k`. Repeat with elements for a compute proxy.
The [recommendation tie breaker](../src/recommend.cpp) uses the active
device byte share for MoE after evidence and policy checks. The separate
[optimizer forecast](../src/optimizer.cpp) uses the following heuristic
for a batch of n tokens.

* Model one read per distinct routed slice. For decode n=1. For prefill
  use up to `min(E,k × n)` distinct slices per block in each microbatch
  of at most 128 tokens. Repeated routes may reuse data. Repeated physical
  reads can cost more than logical traffic.
* Add the host and device terms `max(bytes/bandwidth, 2 × n × active_elements/ops_rate)`.
  Use existing core, topology and power heuristics for bandwidth. Nominal
  compute is 32 GOP/s per effective CPU thread and 6 or 3 TOP/s for CUDA
  or Vulkan before scaling. These assumptions ignore kernel-specific
  unpacking costs. Quantization enters through each tensor's row size.
* Model FP32 hidden activations at the CPU/GPU boundary and two crossings
  per split FFN. With host KV, also charge Q/K/V and attention output per
  GPU block using `4 × (query_heads + KVheads) × (dk + dv)` bytes.
  Assume 8 GB/s discrete transfer and 20 microseconds synchronization
  per crossing. Add existing KV, scheduling and startup terms.
  [Pinned graph code](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-graph.cpp#L3120-L3123)
  motivates a host attention scenario. Exact transfers remain unknown.

These constants are ranking assumptions. The OLMoE smoke timings in
[019](benchmarks/019-moe-execution.md) cover one model and prompt.
Routing distributions, kernel fusion, transfers of indices/logits, thermal
limits, overlap and paging can invalidate the forecast. No precise token
rate or usable long-context claim follows from a successful estimate.
