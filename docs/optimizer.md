# Automatic inference configuration

Choose a local GGUF, a task, a prompt and limits you are willing to give
Miqos. The example assumes the [verified packages](execution.md) under
`build/` and a Release executable under `build/m6c1/Release/`. Substitute
your own model and caps. Omit the GPU cap for CPU only. Installed memory
never grants permission to use it.

```powershell
./build/m6c1/Release/miqos.exe run --task math --ram-mib 8192 --gpu-mib 7000 --prompt "What is 12 times 13?" $model
```

The default is **Instant**. It checks local options and answers once.
**Quick** and **Deep** also run the same request privately to test alternatives.
For example, add `--optimize quick --objective generation --seconds 15`.
Ctrl+C cancels the search and delivery. The budget covers optimization,
including history lookup and trials. Initial hardware discovery, model
inspection, final answer and process cleanup are separate. A blocked OS
call or cleanup can overrun the deadline. Search launches no new trial once
time runs out. The supervisor stops an expired trial's private job.

| Mode | Default seconds | Maximum trial workers | When to use |
|---|---:|---:|---|
| Instant | 0 | 0 | First use or reuse of compatible history |
| Quick | 30 | 7 | A short comparison of promising options |
| Deep | 120 | 14 | Wider search with local refinement and resume |

Use `--seconds 1` through `--seconds 3600` with Quick or Deep. The number
of trials is an independent ceiling. A single feasible choice or a
one-token reply skips trials. Use `--details` for candidates, exclusions,
timings, memory in bytes, search duration, stop reason and fallback count.
A manual `--engine-dir` limits package discovery to that folder. Specifying
both a directory and backend retains the original controlled run unless
an optimization mode or objective is explicit. A backend filter permits
CPU fallback unless `--require-gpu` is also set.

## Generation and feasibility

1. The CLI and adapter identify installed packages and compute evidence.
   The Windows LUID ties each GPU plan to one device. CPU execution remains
   available when optional graphics probes fail. The execution adapter
   enables only compatible b13361 paths. Registry entries still support
   independently reviewed external recommendations, including Strata.
   There is no external process launcher or assumed external timing.
2. `planning::recommend` streams feasible plans to `optimization::generate`.
   [Task, layout, license and quality rules](recommendations.md) and the
   [budget gate](memory.md) apply before scoring. Required context,
   minimum bits, explicit reserves, validation policy and required GPU
   remain hard constraints. The model stays fixed. Advanced cache methods
   require consent. Quality priority excludes them from automatic search.
   The worker checks the actual tokenized prompt and response capacity.
3. Try the normal unreserved thread budget, performance-core count, half
   that count and one thread, only reducing authorized use. On a single
   Windows processor group, test one hardware thread per physical core on
   a subset of each class when representable. Search the required context
   or use binary search for the largest feasible context up to an explicit
   preference or the architecture limit for the context goal. The dense
   memory estimate is monotonic at fixed placement.
4. Scan GPU block suffix lengths and host or device KV with the planner's
   checked byte arithmetic. Retain the lowest predicted cost per backend,
   LUID, thread count, cache type, KV placement, context and offload band
   (below 75% or at least 75%). The output projection is additional to
   the block count. Input embeddings remain on CPU. Include non-local
   staging in both GPU and host budgets. The execution gate additionally
   screens private commit including possible graphics backing.
5. Refine the leading option per backend/device one setting at a time.
   Test 128/64 and 64/64 batch/microbatch for prompts above 64 UTF-8
   bytes and context at least 128, within the existing 128-token envelope.
   CUDA full offload with standard device KV may trial Flash Attention.
   Check backend confirmation, actual batch sizes, threads and affinity.
   These variants require empirical selection. Preserve the adapter's
   existing model loading, pageable CUDA CPU weights and copy buffers.

GPU placement on integrated adapters and MoE execution remain unsupported
by this worker. The planner separately models those cases. New engine or
KV methods need an adapter, a reviewed registry profile, a checked layout
and workspace model, capability evidence and independent validation.
TurboQuant, arbitrary memory locking, mmap switches and custom tensor
splits have no automatic execution path.

## Prediction and objectives

Relative scores have no units of real time. Lower is better. Let f be
the GPU transformer-block fraction, t the thread count, P the number of
fast cores (all physical cores on uniform CPUs). Host capacity H is the
square root of min(16, min(t,P) + 0.5 max(0,t−P)), scaled by the CPU
limit/maximum ratio clipped to [0.25, 1] when available. Device capacity
D defaults to 10 discrete or 4 integrated. With reported maximum bandwidth,
use bytes/s divided by 32 billion, clipped to [2, 40]. Multiply by the
square root of enforced watts / 100, clipped to [0.55, 1.5] when known,
and by 0.75 on mobile battery. These coefficients express policy
assumptions. Unknown telemetry is never reported as a measured zero.

- Decode cost d = (1 − f + 0.02 f) / H + f / D + 0.001 t. Add 0.04 for
  partial placement or host KV on GPU runs and another 0.08 for host KV
  on GPU runs. The host term represents submission and sampling even
  with full offload. The transfer penalty is a proxy. PCIe rate and
  actual sustained bandwidth are unknown.
- First-token cost F = startup + d (1 + prompt bytes / 16). Startup is
  0.5 on CPU or 2 + 1/H on GPU. Total T = F + d (requested outputs − 1).
  The byte count is a pre-tokenization proxy. Advanced caches receive a
  5% cost penalty. Trial variants receive a 1% or 2% exploration penalty.
- Apply the same objective below to observed trial times. F starts at
  worker supervision and ends at first visible stream bytes. T includes
  worker exit. d is worker decode ms / (outputs − 1).

| `--objective` | Minimized cost |
|---|---|
| balanced | 0.7 T + 0.3 F |
| generation | d |
| first | F |
| latency | T |
| context | Maximize context first, then minimize T |
| efficiency | T × estimated host, local and shared allocation sum in MiB |
| responsive | T × (1 + highest budget fraction) × (1 + t/16), with responsive reserves |

Efficiency measures memory-time, not energy. Responsiveness is a proxy for
contention. `--mode throughput` conflicts with the responsive objective.
An explicit objective takes precedence over the speed priority shortcut.

## Evidence, selection and recovery

Keep the initial estimate as the incumbent. Interleave alternatives from
different backends and devices before local variants. Quick admits up to
three candidates within 1.6 times the initial score. Deep admits eight
within three times. After one sample each, keep the initial candidate and
the one or two lowest-cost compatible challengers. Stop after two rounds
if all challengers' upper middle costs are at least 97% of the incumbent's
and none saves memory. Otherwise collect a third sample. Bounded
elimination avoids benchmarking the full placement space. It can miss an
option with a slow first trial or an inaccurate prior.

Only compare full-length trials with the same input count and matching
SHA-256 of generated token IDs. Reject unknown or changed AC state, a
reported peak of at least 80 °C and incompatible power readings. For a
known GPU limit, observed minimum and maximum must stay within 5% of the
starting value. GPU comparisons also distinguish unknown temperature,
below 70 °C and 70–79 °C. Missing limit data permits only current,
low-confidence comparisons. Use `--nvml` for optional NVIDIA readings.
No sensors run continuously outside a job.

Three observations qualify a configuration for a measured decision.
Use median cost m and spread (max − min)/m. Switch if the challenger's
worst cost is more than 5% better than the incumbent's best, or its median
improves by more than the larger of 5% and both spreads with challenger
spread at most 20%. Within 5%, prefer lower memory if the challenger is
within 5% of the initial median, has spread at most 10%, and is at most
two percentage points noisier. Wide spread lowers confidence. The
lowest observed median and the selected candidate may differ.

The default cache is `%LOCALAPPDATA%/Miqos/calibration`. Change it with
`--history DIR` or disable it with `--no-history`. Repeat the command to
resume. Each accepted observation is individually protected with Windows
DPAPI and atomically replaced. No raw prompts or answers are stored.
Records expire after seven days. Match workload digest, locked model
SHA-256, executable digest, engine build, configuration, limits, CPU,
adapter and driver identity, power and temperature conditions. A matching
bucket can require hashing the whole model even in Instant. A miss skips
this scan except where fixture policy requires model verification. If
protection fails, the search can continue in memory. The exploratory
6B.2 probe files use different timings and cannot qualify as this cache.

Recheck live resources for every launch. Observations can raise modeled
high-water requirements. They never authorize memory. A failed or stale
choice can fall back once to a checked default with the same context and
cache precision. A known drop in worker GPU allowance before output can
instead trigger one smaller placement on that device. No retry after user
output. All worker locks, digest checks, job limits and cancellation
remain in force. See [execution](execution.md).

For one dense model with N tensors, L layers, B backend-device pairs,
K cache techniques and up to four thread budgets R, each context scan
costs O(R (N + B K L log M)) for M retained groups, ignoring fixed
registry lookups and adapter scans. Context maximization adds at most
20 bisections. Sorting costs O(M log M), family interleaving and
refinement can cost O(M²), and storage is O(N + M) plus bounded samples.
File hashing costs linear time in bytes with bounded buffers.

For future independent comparisons use the same workload and feasible
limits. For throughput or context, regret is 100 × (reference − selected)
/ reference. For latency or other minimized costs reverse the numerator.
Use positive values in matching units. Reported improvement compares
against the initial candidate only. [Benchmark 012](benchmarks/012-optimizer.md)
contains smoke results. [Benchmark 013](benchmarks/013-validation.md)
reports independent empirical regret against frozen, feasible manual
configurations. The global optimum remains unknown.
