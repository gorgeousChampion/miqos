# Automatic inference configuration

Choose a local GGUF, a task, a prompt and limits you are willing to give
Miqos. The example assumes the [verified packages](execution.md) under
`build/` and a Release executable under `build/m6c3/Release/`. Substitute
your own model and caps. Omit the GPU cap for CPU only. Installed memory
never grants permission to use it.

```powershell
./build/m6c3/Release/miqos.exe run --task math --ram-mib 8192 --gpu-mib 7000 --prompt "What is 12 times 13?" $model
```

The default is **Instant**. It checks local options and answers once.
**Quick** and **Deep** can test the same request privately when a useful
comparison fits. For example, add `--optimize quick --objective generation
--seconds 15 --requests 200`. Set `--requests` to the expected number of
identical cold requests including this one, from 1 (default) to 1,000,000.
It never generates extra replies. One-off work can use history but skips
new trials. Repeated work requires history, so `--no-history` conflicts
with counts above one. Estimates assume the exact inputs recur within
the history lifetime. Do not count unrelated prompts or edits.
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
an optimization mode, objective or request count is explicit. A backend filter permits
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
3. Try the unreserved physical core count, performance-core count, a
   bandwidth proxy of ceil(2√physical) capped at the fast count, half
   the fast count and one thread. Only add strictly smaller budgets. On a single
   Windows processor group, test one hardware thread per physical core on
   a subset of each class when representable. Search the required context
   or use binary search for the largest feasible context up to an explicit
   preference or the architecture limit for the context goal. The dense
   memory estimate is monotonic at fixed placement.
4. Scan GPU block suffix lengths and host or device KV with the planner's
   checked byte arithmetic. Retain the lowest predicted cost per backend,
   LUID, thread count, cache type, KV placement, context and offload band
   (below 75%, partial at or above 75%, full). The output projection is additional to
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

The phase model in `src/optimizer.cpp` estimates time scales, with
milliseconds internally. In `--details`, timing and rate bands round
outwards to powers of two, then extend one further doubling each way.
They illustrate uncertainty. They have no fitted statistical coverage.
Relative cost is normalized to the seed and rounded to hundredths, so
nearby scores can appear equal. The sort uses unrounded cost, plan key
and settings. Memory never breaks a prior tie. Feasibility still uses
the planner's full checked byte envelope and independent execution checks.

### Stage model

Let P be physical cores, F fast physical cores (P on a uniform CPU),
t the authorized threads, W the sum of host and device weight bytes, g
the fraction of transformer blocks on GPU and L the block count. The
worker does not use SMT siblings as additional physical cores.

- Effective compute C counts fast cores fully and extra cores at half
  weight. Host streaming H = 6e6 bytes/ms × min(C, F, 2√P) × frequency
  factor. The limit/maximum ratio is clipped to [0.25,1] or defaults to
  one. Synchronization costs 0.002 t √max(1, logical/P) plus 0.004 ms
  per thread beyond F. A bandwidth ceiling allows extra cores to stop
  helping decode while contributing to batched work.
- Device D assumes 60% of peak bandwidth or 128e6 bytes/ms if unknown,
  scaled by √(enforced watts/100) clipped to [0.5,1.5] if available and
  by 0.75 on mobile battery. An integrated planner target shares H.
  Use S = W ((1−g)/H + g/D). Add cache read cost K from host/device KV
  bytes divided by their rates, scaled by expected occupancy
  min(1, (I + O/2)/context). I = min(context, 1 + floor(prompt bytes/3))
  approximates input tokens and O is requested output tokens. Only actual
  worker tokenization validates the context.
- Per-step overhead B adds synchronization, 0.5 ms for a split or host KV
  on a GPU plan, and GPU submission 1/√C plus dispatch. Dispatch is
  0.1 + 0.01 L for CUDA or 0.25 + 0.004 L for Vulkan. These express
  alternative fixed versus per-layer costs. Decode interval d = S + K + B.
- With A = ceil(I/128), prompt time U = max(A S, W I ((1−g)/(H √(C ×
  min(F, 2√P))) + g/(D J))) + A (K + B) + pipeline. Batched parallelism
  J is 32 for CUDA or 24 for Vulkan. Reserve 16 ms per offloaded Vulkan
  layer for first-shape pipeline work on cold launches. This approximation
  misses new shapes in an already loaded model. Cache and batch variants
  still require real comparisons. Nominal rates are 1000 I/U and 1000/d.
- Cold initialization allows 60 ms plus 200 ms on GPU and one ms per
  decimal MB of package download size as a coarse proxy for startup and
  overlapping integrity and DLL work. Loading allows 10 ms + W/2e6 plus
  device weight bytes divided by 10e6 (CUDA) or 6e6 (Vulkan). Setup adds
  5 ms plus total KV bytes/8e6. These are engineering assumptions about
  staging, dispatch and effective bandwidth. Disk and bus rates remain
  unmeasured. Cold cost Z is the sum of these three terms.
- First token F₁ = Z + U + 0.1 + B. Total T = F₁ + (O−1)d. The first
  output comes from prompt logits. Do not add another full decode interval
  or another prefill to T. Trial cost starts at T + 30 ms for teardown.
  Planning-only resident estimates omit Z and the pipeline allowance.
  The CLI delivers one cold answer and never applies cold timings to
  resident planning. Exact planner calibration can replace whole cold
  first/total estimates only. Protected trial history supplies objective
  measurements independently. Worker load and prompt are nested in
  supervisor first time. Init is supervisor first minus worker first,
  including stream delay. Total already includes worker cleanup.
- Technique risk retains the 5% advanced penalty. Nonstandard batch/flash
  and affinity proposals add 1% and 2% respectively. Driver behavior,
  actual memory channels, PCIe traffic, OS cache and concurrent loads
  remain uncertain. The coefficients are unvalidated outside development.

| `--objective` | Minimized cost |
|---|---|
| balanced | 0.7 T + 0.3 F₁ |
| generation | d |
| prefill | U / I |
| first | F₁ |
| latency | T |
| context | Maximize context first, then minimize T |
| efficiency | T × estimated host, local and shared allocation sum in MiB |
| responsive | T × (1 + highest budget fraction) × (1 + t/16), with responsive reserves |

Efficiency measures memory-time. Responsiveness is a proxy for
contention. `--mode throughput` conflicts with the responsive objective.
An explicit objective takes precedence over the speed priority shortcut.

## Evidence, selection and recovery

Keep a standard incumbent after screening private commit. Interleave
backend/device pairs first, then different CPU thread counts or full
versus partial placement, ahead of batch and affinity refinements.
Prioritize incomplete saved comparisons. Quick takes up to three settings
within 3× seed cost, Deep eight within 5×. Partial evidence can bypass
these ratios. An already complete three-sample pair needs no new work.

Let n be the request horizon and R the incumbent's relevant time (decode
intervals together, prompt, first, or total for other objectives). Use the
smaller of predicted and observed R. Allow up to 0.25 n R for exploration,
reduced to 0.10 n R after a verified comparison. These are uncertain
opportunity allowances. They do not promise savings. A new pair requires
three isolated trials per arm. Subtract compatible samples, charge the
slowest observed total per trial when available, and include any extra
exploratory trial. Before each launch keep room for the cheapest remaining
comparison within the opportunity allowance, time remaining and worker
ceiling. The absolute supervisor deadline still applies. Recheck the cost
of unfinished work after each measurement. Earlier spending is sunk.
Skip creation and full-weight hashing on an uneconomic empty-history miss.

After one sample keep the seed and the fastest one or two compatible
challengers. Stop after two rounds if no challenger beats the current
incumbent by more than 3% on upper middle cost. A completed comparison
remains available on early exit. For separated current wall times only,
report ceil(search elapsed / median worker ms saved) identical requests
to recover search. Future lookup, hashing and OS interference can erase
that saving. A rate gain alone cannot establish wall-time recovery.

Require matching token hashes, counts and AC state. A worker failure
disqualifies its configuration. Resource changes, cancellation, a failed
seed or session drift stop trials. An invalid observation can yield to
an alternative before one retry. Stop at two invalid observations.
A thermal stop takes precedence. GPU trials require a known enforced
limit and temperature. Reject peaks at or above 80 °C. Every min/max
must stay inside ±5% of the starting limit. For one device require
pairwise overlapping limit ranges and the same thermal class (below
70 °C or 70–79 °C). Overlap alone cannot prove equal power.
A wider band would confound throttling with performance differences.
Use `--nvml` for optional NVIDIA telemetry. Estimates still work without it.

Compare three samples per configuration using median cost m and spread
(max−min)/m. Switch when the worst challenger beats the incumbent's best
by more than 5%, or its median improves by more than 5% and both spreads
with challenger spread at most 20%. For a memory tie-break require
overlapping ranges, medians within 2%, both spreads at most 10%, challenger
spread at most two points higher, and cost within 5% of the seed.
Efficiency directly optimizes memory-time. Wide spread lowers confidence.

The default cache is `%LOCALAPPDATA%/Miqos/calibration`. Change it with
`--history DIR` or disable it with `--no-history`. Repeat the command to
resume. Each accepted observation is individually protected with Windows
DPAPI and atomically replaced. No raw prompts or answers are stored.
Records expire after seven days. Match workload digest, locked model
SHA-256, executable digest, engine build, configuration, limits, CPU,
adapter and driver identity, power and temperature conditions. A matching
bucket can require hashing the whole model even in Instant. A miss skips
this scan except where fixture policy requires model verification. If
protection fails, stop spending on repeated work. Version 2 records add
prompt, load and startup timings. Old protected records are preserved
in their original namespace. The exploratory
6B.2 probe files use different timings and cannot qualify as this cache.

Recheck live resources for every launch. Observations can raise modeled
high-water requirements. They never authorize memory. A failed or stale
choice can fall back once to a checked default with the same context and
cache precision. A known drop in worker GPU allowance before output can
instead trigger one smaller placement on that device. No retry after user
output. All worker locks, digest checks, job limits and cancellation
remain in force. See [execution](execution.md).

For one dense model with N tensors, L layers, B backend-device pairs,
K cache techniques and up to five thread budgets R, each context scan
costs O(R (N + B K L log M)) for M retained groups, ignoring fixed
registry lookups and adapter scans. Context maximization adds at most
20 bisections. Sorting costs O(M log M), family interleaving and
refinement can cost O(M²), and storage is O(N + M) plus bounded samples.
The prefix uses at most eight representatives. There are at most 14
worker launches and three samples per candidate, so scoring scans are
linear in M per pass. File hashing is linear in bytes with bounded buffers.

For future independent comparisons use the same workload and feasible
limits. For throughput or context, regret is 100 × (reference − selected)
/ reference. For latency or other minimized costs reverse the numerator.
Use positive values in matching units. Reported improvement compares
against the initial candidate only. [Benchmark 012](benchmarks/012-optimizer.md)
contains smoke results. [Benchmark 013](benchmarks/013-validation.md)
reports independent empirical regret against frozen, feasible manual
configurations for the prior optimizer. [014](benchmarks/014-adaptive.md)
uses those prompts for development. [015](benchmarks/015-heldout.md)
tests this policy on fresh prompts with isolated history on the same
hardware and weights. Its held-out results are excluded from calibration.
