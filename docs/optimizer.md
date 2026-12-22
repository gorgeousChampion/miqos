# Automatic inference configuration

Choose a local GGUF, a task, a prompt and limits you are willing to give
Miqos. The example assumes the [verified packages](execution.md) under
`build/` and a Release executable under `build/m6c5/Release/`. Substitute
your own model and caps. Omit the GPU cap for CPU only. Installed memory
never grants permission to use it. See [cache consent and context capacity](kv-cache.md)
for `--kv`, `--capacity` and long prompt files.

```powershell
./build/m6c5/Release/miqos.exe run --task math --ram-mib 8192 --gpu-mib 7000 --prompt "What is 12 times 13?" $model
```

The default is **Instant**. It checks local options and answers once.
**Quick** and **Deep** can test the same request privately when a useful
comparison fits. For example, add `--optimize quick --objective generation
--seconds 15 --requests 200`. Set `--requests` to the expected number of
identical cold requests including this one, from 1 (default) to 1,000,000.
It never generates extra replies. By default one-off work can use history but skips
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
   These variants require empirical selection. [022](benchmarks/022-memory.md)
   adds two measured challengers to ordinary copy loading on eligible
   plans. Whole-file mmap must fit the live physical envelope. CUDA
   pageable staging leaves the CPU weight policy intact. Both retain
   the copy commit screen. No automatic locks.

GPU placement on integrated adapters remains unsupported by this worker.
Static [MoE execution](moe.md) requires explicit opt-in. New engine or
KV methods need an adapter, a reviewed registry profile, a checked layout
and workspace model, capability evidence and independent validation.
TurboQuant, arbitrary memory locking and custom tensor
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
  decimal MB of required DLL bytes as a coarse proxy for startup and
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
- Experimental cache choices carry a 5% cost penalty plus a small
  adjustment for more aggressive compression. Nonstandard batch/flash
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

Keep a standard incumbent after screening private commit. Give each
eligible backend a representative before loading alternatives, MoE
families and remaining device, cache, thread and offload refinements.
Use the existing trial limits. See [023](benchmarks/023-backends.md)
for initialization recovery and measured limitations.
Prioritize incomplete saved comparisons. Quick takes up to three settings
within 3× seed cost, Deep eight within 5×. Partial evidence can bypass
these ratios. An already complete three-sample pair needs no new work.

Let n include the current request. R is the smaller of forecast and
observed relevant time (all decode intervals for generation, prompt for
prefill, first for responsiveness to the first token, total otherwise).
The measured spread d is the range divided by the upper middle cost of
the incumbent's available observations, or zero without measurements.
Use a speculative allowance f = max(0, 0.10 − d), reduced to
max(0, 0.05 − d) after a verified comparison. These are conservative
planning assumptions, not calibrated probabilities. For lookup time L,
estimated recoverable time is (n − 1) max(0, f R − L). An initial screen
uses L = 0 to skip unnecessary new stores. Recheck with measured
lookup and restore time before launching any trials.

Each comparison needs three isolated observations per configuration.
Subtract strict compatible samples. Charge the larger of forecast trial
time, slowest observed total and any cost-only floor. Include extra
exploration and elapsed optimization time. Require that the cheapest
remaining complete comparison fits the allowance, remaining deadline
and worker ceiling. Recheck after each measurement. An explicit
`--optimize deep --force-calibration` waives only the payback gate,
even for one request. It requires persistence. Unavailable storage,
deadlines, safety checks and early stopping still apply.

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

Compare three samples per configuration using the selected objective.
Switch only if the worst challenger observation costs less than 95% of
the best incumbent observation. Keep the incumbent on overlap or ties.
Efficiency directly optimizes memory-time. Reuse of a partial set
supports resuming work but cannot by itself select a challenger.

## Persistent profiles

Automatic runs consult the protected store on demand. The default root
is `%LOCALAPPDATA%/Miqos/calibration`. Use `--history DIR` to isolate it
or `--no-history` to disable it. Ordinary users can repeat their request.
A saved configuration supplies measured evidence to today's eligible
candidate set. It cannot create a candidate, authorize experimental
settings, change context or override a live check.

For example, use the local Stories fixture from the repository root.
The check performs verification and Instant selection without generating
a reply. The last command requests fresh bounded Deep trials and delivery.

```powershell
$cli = '.\build\m6e\Release\miqos.exe'
$store = '.\build\m6e\example-store'
$request = @('run','--history',$store,'--task','completion','--ram-mib','1536','--context','128','--tokens','16','--prompt','Once upon a time','build/stories15M-q4_0.gguf')
& $cli profiles list --history $store
& $cli @request --profile-check --details
& $cli @request --optimize deep --seconds 5 --recalibrate
```

Use the opaque ID printed by `profiles list`. Supply the same history
root as above, or omit the final `--history DIR` for the default.

| Operation | Command after `miqos` |
|---|---|
| Inspect settings, accepted trial time, range and memory peaks | `profiles show ID --history DIR` |
| Re-evaluate a saved candidate with its original request | `run ... --optimize deep --seconds 5 --recalibrate-id ID` |
| Remove a single saved configuration | `profiles remove ID --yes --history DIR` |
| Explicitly remove managed v4 profiles in one store | `profiles clear --yes --history DIR` |

Recalibration skips restored votes. A targeted challenger competes with
the safe incumbent. Targeting the incumbent leaves alternatives available.
The ID must belong to this request and a current candidate. Use general
recalibration when the hardware or workload has changed. Each first
successful fresh save replaces that candidate's previous sample set.
A cancellation can therefore leave partial new evidence. Accepted worker
time excludes discarded trials and parent overhead. See the optimizer's
elapsed time for session cost and improvement percentage for observed
selection benefit. Zero means no measured promotion.

### Compatibility and storage

`include/profiles.hpp` exposes `list_profiles`, `ProfileInfo`,
`ProfileState` and `remove_profile`. Listing reports storage health and
sample count. Request-specific evaluation uses `open_history`,
`History::restore` and the normal optimizer. A complete file still needs
live validation. A partial file can resume with eligible observations.

- Stable identity covers CPU model, topology, class masks, clock ceiling,
  instruction capabilities, physical memory, adapter PCI and device
  identity, deployment, VRAM and driver. Boot-local adapter LUIDs are
  checked during execution and excluded from v4 persistence.
- The request binds AC state, CPU limit, telemetry policy, authorization,
  reserves, workload and prompt digest, objective, context, output length
  and quality policy. AC or CPU limit changes conservatively miss.
  Volatile free memory is never restored.
- A short SHA-256 prefix of request and executable routes possible hits.
  Full binding includes the locked model SHA-256 and executable digest.
  Saved settings identify architecture, quantization, backend build,
  offload and MoE blocks, output and cache placement, KV method, loading,
  threads, affinity, attention, batch and microbatch. Neither a prefix
  nor file metadata proves compatibility. Unrelated misses normally
  skip full model reads. A write, fixture check, matching legacy bucket
  or explicit check can require one. Already verified model identity is
  reused only within the locked session. Worker dependency verification
  remains mandatory.
- One current-user DPAPI file under `profiles4` holds up to three trials.
  No prompt or generated text is saved. Digests and timing records are
  sensitive and DPAPI does not defend against code running as that user.
  Each file is capped at 16 KiB, with 512 managed IDs maximum. Refuse
  growth on overflow. Listing exposes truncation. A short exclusive
  writer lock, flush and same-directory atomic replacement protect each
  update. Ignore an interrupted staging file and discard it on the next
  write. Clear removes IDs individually and can be resumed.
- Stale (over seven days from creation), future, unreadable and unknown
  schema records cannot vote. Preserve unknown versions. Existing v3
  buckets keep their original host and executable bindings and remain
  readable on exact matches. No automatic import, deletion or conversion
  of incompatible timings. Clear covers v4 only. The exploratory 6B.2
  timings remain separate. If protection fails, fall back to current
  estimates and avoid spending on unaffordable repeated trials.

### Operating conditions

GPU limits and temperature are checked per observation. Require a valid capture
and current ±5% limit fit, known driver and temperature, start temperature
change ≤5 °C and no change of thermal class. Up to 10 °C in the same
class with measured limits inside ±15% of the current limit can only
increase the trial time forecast. Such records cannot vote or reduce
the sample count. Reject larger drift. Graphics clock extrema describe
the trial, since idle clocks do not predict clocks under load.

With `--details`, `History lookup` identifies the failing lookup stage.
`bound` means the identity was computed. Per-slot results distinguish
accepted samples, cost-only drift, incompatible conditions, corrupt or
expired records and compatible peaks that do not fit. A missing
candidate record can also mean no matching backend, build or settings.
`reused` counts strict records, not conclusive comparisons. The profile
timing line separates file work, hashing, decryption, parsing
and eligibility. A fixture digest measured before lookup appears in
`model_sha_ms` even when lookup reused it. See
[016](benchmarks/016-reliability.md) and [024](benchmarks/024-profiles.md).
Unmeasured Vulkan cold first-token and total bounds are shown as unknown
because first-use pipeline work is unbounded by the resident heuristic.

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
