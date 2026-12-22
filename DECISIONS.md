# Miqos engineering decisions

Keep this record across sessions. Add dated entries when evidence changes
an important decision. Link any replacement to the entry it supersedes.

## Windows execution boundary · 6A retained in 6B.1 · 17 December 2026

Use a short-lived worker with the pinned b13361 ABI, locked files, SHA-256
checks, explicit DLL loading, PCI identity checks and a Windows job.
The parent cannot authorize memory from its DXGI snapshot alone. The
worker rechecks immediately before load and monitors its own local and
non-local usage. Shared GPU memory consumes both the combined GPU allowance
and RAM. Device-wide telemetry cannot replace process-specific counters.
A DLL path or cached modification time cannot prove integrity. Keep
verification even though it costs time. See [execution](docs/execution.md),
[memory](docs/memory.md) and [benchmark 010](docs/benchmarks/010-integrity.md).

## Layer counts and host storage · 6B.1

For [b13361](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1855-L1879),
each GPU suffix ends with the output projection. Input embeddings stay on
the CPU. The earlier assumption of 21 blocks and CPU output at `-ngl 21`
mispriced both weights and split KV. The real Qwen directory and direct
buffer logs agree on 20 blocks plus output. Require at least one block.
Check these semantics again on engine upgrades. See `planning.qwen_cuda`.

Using the same 64 MiB staging estimate for CUDA and Vulkan failed all 12
6A capped CUDA trials. Simply reducing CUDA layers can increase pinned
host storage. Use [b13361 no_host](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1316-L1348)
for CPU weights, budget CUDA transfer buffers separately and keep the
combined cap. [Budget assumptions](docs/recommendations.md) are conservative
estimates. Revise them with per-process high-water evidence. Full CUDA has
live evidence. Qwen partial still needs adequate free RAM.

Allow one fresh worker after a known pre-load GPU allowance reduction.
Require fewer blocks, same adapter, same context and cache precision, and
repeat the normal checks. Reject unknown budgets, crashes and retries after
output. Never raise the user's caps or terminate other workloads to fit.

## Performance evidence · 6B.1

Separate fresh-process latency from resident requests with empty KV.
Ollama's empty preload leaves substantial first-use work. Its default
template reuses a prefix during warm requests. Disabling Flash Attention
also changes cold decode substantially. [Benchmark 010](docs/benchmarks/010-integrity.md)
records matched comparisons and remaining uncertainty. Avoid attributing
the delay to a specific compiler or kernel without a trace.

Keep calibration opt-in and separate from shipping code. Use explicit
bounded trials, per-trial files and protocol identity checks. Retain raw
failures. No startup sweep, automatic ranking changes or cache promotion
from these exploratory samples.

## Verification and identity reuse · 6B.2 · 17 December 2026

For b13361 CUDA, hash ggml-cuda.dll alongside the remaining DLLs when
at least two threads are available. Check the complete locked set before
the first engine load. Each new worker, including a retry, starts with
no trust. The bounded resident probe alone amortizes verification over
requests in the same worker. A persistent service would extend the model,
driver, DLL and cancellation lifetimes. Revisit only with explicit session
ownership, unload and pressure semantics. Never persist file metadata as
proof of content. The equal-size substitution test exercises this rule.

Carry the parent's unique discrete PCI address and vendor/device IDs with
the LUID. Match the backend and revalidate the full identity in the worker
immediately before loading. Use fresh worker budgets and refresh the parent
on replanning. NVML is opt-in and no longer runs just to select a backend.
The isolated identity timer fell to microseconds, but CUDA initialization
absorbed most of that delay. Overlapping another discovery with verification
did not consistently help. See the baseline, hash, identity, overlap and
nvml runs under build/m6b2 and execution.isolation. Revisit the residual
initialization cost with driver-level timing evidence.

## Calibration evidence · 6B.2

Keep one bounded session per trial and clear KV before each resident
request. Use explicit GPU and RAM caps. The screen uses 5000 MiB for
an intermediate split. Keep 3500 MiB as a separate, longer two-run test
with 23 threads on this host. Its preliminary 5300 MiB available RAM
screen leaves about 517 MiB above the parent estimate for worker startup.
Defer before dispatch under pressure. Retain actual failures and stop
instead of launching the next candidate. Revisit screens with evidence
on other hosts. They cannot grant memory or replace the execution guard.

Version 2 groups by protocol, case and observed conditions. Separate
power limits even on the same AC laptop. The nine Qwen screen trials all
matched token IDs but showed different power envelopes. Matching a short
prefix cannot establish task quality. The longer capped and full CUDA
answers diverged after 134 tokens despite reaching the same sum. Reject
mismatched output from adaptive comparisons. Do not promote exploratory
results to the optimizer. A future importer needs repeated comparable
samples, quality evidence and a fresh resource check. Trial checksums
detect accidental changes only and never authorize DLL or model trust.

## Automatic selection · 6C.1 · 17 December 2026

The owner authorized automatic optimization. This supersedes the 6B.1
restriction on shipping calibration for explicitly requested Quick and
Deep runs. Keep the 6B.2 restriction on promoting exploratory samples.
Those trials use different executables, workload boundaries and power
conditions. Reuse their verified envelope for b13361 and their test cases.

Stream feasible plans out of the existing recommendation gate, reduce
by placement family and refine one setting at a time. Use a deterministic
relative cost heuristic followed by a bounded elimination round and
repeated comparisons against the original plan. This avoids a Cartesian
benchmark sweep and any training dependency. Require matching token
sequences, comparable conditions, three observations and a margin over
noise. Reject material output changes even when the answer looks plausible.
The 011 power variation and diverging capped answers motivate these gates.
See optimizer.policy and planning.qwen_cuda. Revisit the prior and search
width only with independent regret measurements in 6C.2.

## Search lifetime and evidence · 6C.1

Use the same short-lived, guarded execution for calibration and delivery.
Measure the actual prompt and requested output rather than extrapolating
from a reduced workload. Hide trial streams and compare token ID digests.
One console handler spans the search. A deadline ends the current private
trial job, never the user's other processes. Cancellation suppresses the
final answer. The duration covers search, with final delivery separate.
Read live resources before each dispatch and independently in each worker.
Retain the single lower-placement fallback on a known pre-load reduction.

Store each accepted sample separately using current-user Windows DPAPI
and atomic replacement. Recheck the model under its read lock, executable
digest, workload, exact configuration, device, driver and power identity.
Expire records after seven days. Treat them as ranking evidence only.
Never restore commands, flags, code, authorizations or memory availability.
If protected storage is unavailable, continue in memory. The Windows
sandbox refused protection in the pilot. A normal account persisted all
seven Quick rows and Deep reused them. Avoid a plaintext fallback.

## Spread and GPU host work · 6C.1 refinement

Amends the noise gate in [automatic selection](#automatic-selection--6c1--17-december-2026).
The first Stories run showed three unpinned eight-thread decode times
of 4.28–7.45 ms versus 12.77–22.60 ms on the incumbent. Relative range
alone rejected even this separated result. Accept a challenger when all
three costs beat the incumbent's best by more than 5%, while retaining
the low-confidence label for high spread. Keep the conservative median
and resource tie rules otherwise. No change to comparability requirements.

Full GPU placement previously set host work to zero, making a single
thread the inevitable speed estimate. Include host submission and
sampling work even when every block is on the device. The coefficients
are dimensionless heuristics. The optimizer.policy regression covers
both changes and a one-thread reservation. See benchmark 012. Revisit
with independent workloads, hardware and objective-specific regret.

## Independent reference boundaries · 6C.2

Freeze the held-out workloads, manual reference pool, ordering and
criteria in [013-plan](docs/benchmarks/013-plan.md) before measuring.
Manual CLI runs share the worker checks and cold process boundary.
Server and resident probes have different timing and enforcement, so
mixing these into cold regret would reward a different lifecycle.
Keep validation measurements outside calibration storage. Revisit
resident regret when a production resident lifecycle is available.
The 012 logs show equal backend predictions and the allocation tie
break favoring Vulkan. Retain that behavior throughout evaluation.

## Asynchronous probe output · 6C.2

The third flash probe published REQUEST 2 before the supervisor drained
the final three bytes. Its token IDs matched the other two trials.
Use the final TOKENS marker as the end of the output stream and require
identical token ID digests to give consistent text across probe runs.
Preserve the initial analysis and logs. A hardware rerun would replace
the evidence for this parser error. See the regression in test_validation.py
and [013](docs/benchmarks/013-validation.md). Revisit framing for future
probe formats or if earlier request boundaries become ambiguous.

## Workload costs and calibration horizons · 6C.3

Supersedes the undifferentiated prior and fixed shortlist order in 6C.1.
The 013 trace showed that the memory tie-break decided between different
runtimes and that batch variants could exclude every other CPU thread
count. Split cold start, loading, prompt and decode work, model finite
memory bandwidth and retain distinct thread and placement families.
Use rough stage ranges and actual compatible samples. Do not install a
per-vendor preference or feed 013 measurements to the runtime. The
shipping CLI launches one cold worker per answer. An explicit request
count estimates opportunities for protected reuse, never a resident
worker or permission for additional replies. Revisit with independent
6C.4 evidence and a separately verified resident lifecycle.

## Trial value and power compatibility · 6C.3

Amends 6C.1 search and evidence handling. One exact request cannot
recover a multi-worker comparison. Require an explicit reuse horizon,
budget for three samples per configuration, and reconsider after each
observation. Keep the prior worker deadline, trial ceilings and resource
checks. Skip new history creation on an uneconomic miss, still restore
matching records and stop spending after a persistence failure. Version
the DPAPI payload to bind measured prompt, loading and startup times.
No reuse of old records without these fields. Preserve the old buckets.

013 accepted two GPU samples from eight attempts. Keep the +/-5% limit
rule, require known GPU readings and intersect same-device ranges.
Schedule alternatives ahead of one retry. Reject unlike outputs, missing
or incompatible power evidence and excessive temperature. A worker error
disqualifies that configuration. Session changes stop trials. Revisit
only with new operating-point evidence. Synthetic policy tests cover
power shifts, stale budgets, early cost stops and verified incumbents.

[014](docs/benchmarks/014-adaptive.md) exercised the alternate backend
after an invalid CUDA observation. The 45-second search spent 22.6 s
without a conclusion. Re-evaluate the time allowances and uncertainty
on new workloads in 6C.4. Keep both 013 and 014 out of the independent
test pool. Faster decode in development did not establish lower total
time for short CPU deliveries.

## Independent transfer check, 6C.4

Freeze [015](docs/benchmarks/015-plan.md) before measuring. Use the
previously isolated Release binaries and verify hashes. Treat unseen
text on familiar hardware and weights separately from model or hardware
transfer. Use private, disjoint seed histories. Require complete manual
medians and separate power sensitivity from the descriptive AC results.
Do not use resident server timing to rank cold workers or reuse training
prompts from 013/014. Revisit with additional approved models and devices.

## Probe response boundaries in 015

Extend the 6C.2 asynchronous output rule to intermediate requests.
In 3-cuda8 the last eight bytes of warm-up followed its timing marker.
Splitting at that marker alone gave conflicting text hashes despite
identical token IDs. Require identical full streams for identical
sequences of token hashes. For conflicting splits accept only a unique
observed split corroborated by all three text digests from a confirmed
raw server session. Fail closed otherwise. Retain the original files.
Tests in benchmarks/test_heldout.py cover delayed bytes, absent
corroboration and changed streams. Revisit when the probe frames each
answer separately. Shipping execution and the frozen criteria are unchanged.

## GPU history lookup and admission, 6C.5

Amends 6C.3 power compatibility. In 015 the first two Ask seeds
persisted two and one protected records, yet subsequent lookups finished
before a full Qwen hash was plausible. Exact instantaneous enforced mW
and a temperature bucket could hide the whole store. The old logs cannot
identify which key field changed. The third seed saved nothing.

Use version 3 bindings and retain the old namespace untouched. Match
the host, driver, AC and CPU limits exactly. Check GPU conditions on
each protected sample after lookup. Revalidate the original ±5% capture
gate and current conditions. Small start-temperature shifts up to 5 °C
within the same thermal class may qualify. Up to 10 °C and ±15% power
drift may only raise projected trial cost. These conservative planning
bounds are assumptions. Do not count such hints as hits, lower memory
requirements or infer speed from idle clocks. Reject larger changes and
missing readings. Revisit only with controlled operating-point evidence.
See execution.isolation and benchmark 016.

## Cost and incumbent protection, 6C.5

Supersedes the 6C.3 opportunity fractions and median-only or memory
tie promotions. All 225 deliveries in 015 made zero calibration attempts.
A shorter median for those blocks could not repay a search. The long
horizon Story lookup sometimes selected a different thread count for
decode, while request time included lookup and startup. Charge remaining
requests for lookup, include search elapsed and bound speculative gains
by 10% less observed spread (5% after a comparison). Preserve the
incumbent unless three compatible observations per arm separate by
more than 5% on the requested objective. Keep an explicit Deep payback
override for deliberate experiments. Deadlines, safety, diminishing
returns and the evidence standard still apply. Revisit these assumptions
with paired measurements on new workloads. See optimizer.policy.

## Standalone evidence, 6C.5

Use the existing Windows runner lock, process monitor, AC and RAM
screens, manifest binding and per-launch sealing. A PowerShell front end
selects small suites. Independent stores per round isolate comparisons.
Keep failed or inconclusive launches closed. Interruptions retain a
separate record and resume with a new log. The [016 smoke](docs/benchmarks/016-reliability.md)
verified partial and no-op resume, real GPU hits and an operating-point
rejection. A hit alone does not demonstrate a ranking benefit. Keep
calibration separate from independent evaluation. Revisit the suite
protocol if the CLI, hardware coverage or measurement lifecycle changes.

## KV storage and capability boundaries, 6D.1

Keep the hashed b13361 adapter. The [context checks](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-context.cpp#L4385-L4414)
require Flash Attention for quantized V. The [cache allocator](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-kv-cache.cpp#L255-L373)
also allocates per-layer rotations and host tables. Charge these separately
from payload. A type enum or CLI parser cannot establish kernel coverage.
Gate new pairs on isolated allocation and decode evidence and explicit
consent. Revisit on build, device or architecture changes. Do not import
fork enum values. TheTom turbo2 uses 43, which means F8_E4M3 here.

## Cache consent and capacity, 6D.1

The isolated 8-token runs in build/m6d1/pairs confirm BF16 on Stories
CPU and BF16, Q8/F16, Q8/Q8, Q8/Q4 and Q4/Q4 on full Qwen CUDA.
Restrict these CUDA paths to 10de:28e0, matching Qwen2 attention
geometry and at most 4096 tokens. These tests do not prove partial,
other-device, architecture or quality support. BF16 saves no space.
Keep it explicit. Require --kv auto or the chosen pair for new lossy
formats. Keep quality priority at FP16 and preserve legacy --advanced.
Use required Flash as the baseline of quantized V, distinct from an
optional tuned FP16 override. A failed worker cannot change precision.

Include the Windows private commit ceiling in the monotone capacity
search before picking a context. Checking only after selection could
discard every placement even when a shorter preferred length fits.
At 5300 MiB GPU the live 8192 MiB RAM request chose host FP16.
6700 MiB instead required device Q4 and succeeded. See optimizer.policy,
planning.qwen_cuda and 017. Revisit the heuristic caution margins with
independent evidence. Allocation cannot certify retrieval or speed.

## Exclude Q4 keys after quality failure, 6D.1

Supersedes admission of Q4/Q4 in fb5c428 above. Remove it from the
default registry, automatic consent and shipping CLI. Keep only the
test probe. At 4K it missed all three single-position facts. The short
prompt gave 153.46 sampled suffix perplexity against 34.69 for FP16
Flash and repeated digits. The memory win is real but did not preserve
the answer. No kernel or model attribution from one build. Q8/Q4 and
Q8/Q8 each matched the three FP16 single-code successes. Every format
missed the multi-code task. Keep the surviving choices experimental.
Revisit with a corrected backend, independent retrieval tasks, broader
corpus log loss and matched power. See [017](docs/benchmarks/017-kv.md).

Replay the same tokenized input after the timed answer. Teacher-force
up to 16 suffix labels and compare a bounded next-token distribution.
This avoids storing full vocabulary logits or scoring diverged prefixes.
The bucketed divergence loses information. GPU power drift disqualifies
the descriptive timings from automatic promotion. Preserve each
observation independently of the optimizer history.

## Bounded UTF-8 prompt input, 6D.1

Accept one local fixed-drive UTF-8 file up to 1 MiB, with an optional
BOM. Read through a locked handle and validate bytes before dispatch.
Use the same prompt text for prediction, history identity and delivery.
Keep contents in the private worker mapping and bound the tokenizer
buffer to the approved context minus the reply. This avoids the 8 KiB
ingress limit and a larger worker command line. Revisit only with a
measured need beyond 1 MiB or an explicitly scoped streaming design.

Release and Debug verified BOM, malformed UTF-8, oversized files,
token overflow and conflicting sources. The 11,135-byte Qwen smoke
processed 2,700 input tokens at 4K. Automatic selection kept full GPU
placement with Q8/Q4 under 6,700 MiB RAM and 5,310 MiB GPU caps.
See [017](docs/benchmarks/017-kv.md). The formula and backend upgrade
constraints are in [KV cache and context planning](docs/kv-cache.md).

## 6D.2A - Explicit shard sets and conservative MoE inventory

Use 2-32 caller-supplied, ordered standard shard names in one directory.
Do not follow metadata paths or silently assemble sibling files. Bound
aggregate directory and tensor counts, retain relative tensor offsets by
shard, require matching indices and totals and compare repeated metadata
byte for byte against the first file. A continuation may omit model metadata.
Names and headers cannot authenticate payload provenance. A future loader
must verify and lock the whole set. Keep single-shard inspection partial.

Separate name-based byte inventory from strict shape and coverage checks
for planning. A router can change its selection every token. Never scale
resident bytes by the active fraction. Release reader and synthetic shard
tests passed 6/6. Revisit strict matching with documented exporter variants
and actual split files.

## 6D.2A - Static placement and routed work

Pinned b13361 common/arg.cpp and common/common.h lower cpu-moe and
n-cpu-moe to CPU buffer overrides. Model the GPU suffix including output,
then override whole packed routed projections on overlapping prefix blocks.
Keep shared branches and routers with the block. Accept only complete uniform
layouts. Keep dynamic cache fields disabled and reject MoE and split execution
until locked files, package bindings, device allocation and numerical parity
can be tested together. The overriding patterns are typed plan output only.

Model copy and hypothetical file-backed commit separately. A mapping provides
no residency discount. WDDM staging is one allocation checked against both
caps. Use quantized active bytes and per-pool element counts for hypothetical
ranking, with a high-fanout prefill scenario. Existing dense forecasts would
charge inactive experts and split traffic by layer count. Replace MoE
heuristics only with matched prompt, routing, power and device observations.
Targeted Release checks passed 10/10 including changing budgets and all
routed weights on CPU with shared branches on GPU.

### 6D.2A follow-up - Physical fit and job limits

The synthetic 14.3B case fits the sampled physical envelopes at 4K
but the copy scenario reserves 9557 MiB including graphics backing.
Keep the generic physical search separate from the optional commit
filter and warn when the current worker cap would exclude a plan.
Do not lower that cap check or use expected paging as capacity.
Charge possible host-KV Q/K/V and attention output transfers in the
ranking scenario. Revisit with allocation and transfer traces. The
full-scale fixtures construct only directories, with no weight bytes.
Both configurations passed all 30 tests.

## 6D.2B - Controlled static execution supersedes the MoE-only execution guard

Keep split execution blocked. Require explicit --moe-static and CPU or CUDA,
one sequence, an independent output projection and FP16 KV. Exact block
requests cannot be relaxed. Unconstrained static placement may use the
existing single pre-load retry after a verified GPU allowance reduction.
No tuning, history reuse, user regexes or dynamic expert cache.

b13361 exposes no public C weight iterator on a loaded model. Keep the
verified locked FILE* loader. A custom tensor loader would own file
transfers and optional tensor semantics. Instead use cb_eval to inspect
persistent weight buffers on the first graph, before emitting any token.
Compare every named weight, type, byte count and exact CPU or selected
GPU buffer type with the inspected manifest. Missing observations, copies
without originals and ignored overrides cannot establish conformance.
Keep pattern strings and the sentinel-terminated array alive through model
destruction. The OLMoE profile needs full-width Q/K norms and the declared
FFN width. Synthetic CPU tests and CUDA probes including Qwen2 shared
branches passed. Revisit if a new ABI adds public introspection, or a
verified kernel changes graph visibility.

### 6D.2B - Verified placement with quality differences

The 195-weight OLMoE Q4_K_M copy path verified CPU, full CUDA,
conventional partial offload and static CPU expert overrides. At 2048
MiB an exact full GPU request failed preflight. The bounded planner
found executable placements at 2048 and 3500 MiB. Keep exact placement
failures closed. Retain the existing single pre-load retry for a known
decrease in GPU allowance when no exact placement was requested.

Only full GPU and the 2048 MiB configuration returned the expected
retrieval answer. All configurations used identical prompt tokens and
FP16 KV. Successful buffer verification establishes weight placement
while quality parity remains unverified. Keep MoE explicit and omit
automatic tuning and history reuse. Do not retune memory reserves from
one cold sample. Revisit with matched power, several prompts and per-op
traces if needed. See docs/benchmarks/019-moe-execution.md.

## 6D.2C - V1 scope freeze

The owner froze V1 through 7C in ROADMAP.md. Ship a reliable lightweight
hardware-aware local application for non-technical users. Limit independent
scope expansion to genuine correctness, security or safety defects. Keep
post-release work in RESEARCH_BACKLOG.md and avoid dependencies or
abstractions solely for those candidates. Revisit after release or on an
explicit owner scope change.

## 6D.2C numerical controls on b13361

Use the locked model and guarded context, clearing KV between the explicit
llama_process batch, direct llama_decode forced replay, route observation
and prompt suffix scoring. The initial check020 GPU replay sampled router
nodes and changed first logits by up to 0.712. The same GPU control with
observation isolated in a third pass gave zero error. Graph callbacks can
change scheduling or fusion. Treat sampled routes as a separate diagnostic,
never as proof of the exact routing during timed generation. Revisit with
non-perturbing backend tracing. Preserve the 019 raw prompt and report
instruction compliance separately from the first answer.

## 6D.2C static search and eligibility

Supersedes the 6D.2B prohibition on *opt-in* automatic static placement.
All seven original outputs and suffix scores reproduced. Across 11 controls
the direct b13361 replay matched every first logit and greedy choice, yet
the automatic lower-cap placements missed retrieval. A speed win or a
successful tensor audit cannot establish answer quality. Require explicit
--moe-auto consent, single-file audited CPU/CUDA and F16 only. Deny strict
quality requests. For timing promotions require first-logit byte identity
as well as generated IDs, conservative even for tiny rounding differences.
Version MoE history keys with the CPU expert prefix. Dense keys stay intact.
No blind cross-placement retry. Revisit after independent quality validation.

Retain distinct expert families in the existing bounded optimizer and use
uniform expected fanout for prefill. Dense, shared and router weights count
on their block device. No residency discount for sparse activation.
Benchmark 020 shows large speed ratio errors on this hardware. Avoid fitting
new hardware constants to one model or assuming measured transfer rates.

## 6D.2D independent evaluation

Freeze 021 before inference. Use separate held-out text, fixed 020 splits,
direct b13361 reference calls within guarded workers, and ordinary optimizer
economics at ten requests. Keep automatic placement experimental. Do not
fit forecasts on held-out rows or pool older prompts. Separate content
failures from numerical disagreements and abstain from regret scoring
where quality or length makes a comparison invalid. Revisit promotion
only with repeated independent evidence. See docs/benchmarks/021-plan.md.

## 6D.2D outcome and V1 eligibility

Keep automatic static MoE opt-in with Instant initially selected. The
[021 smoke](docs/benchmarks/021-moe-validation.md) had 208/208 matching
same-placement direct choices. All 17 responses passed the narrow content
gate but failed exact compliance. Full GPU even contradicted the first
answer in both factual runs. Fast, numerically consistent execution does
not guarantee an acceptable answer. Two prompts cannot overturn the
retrieval failures in 020.

Keep the baseline optimizer and calibration economics unchanged. The
underprediction combined an optimistic CPU interval with a pessimistic
full GPU interval. Power snapshots also varied. The restricted placements
beat conventional partial offload on decode in this sample, yet CPU alone
had the lowest first-token latency. Instant semantic decode regret was at
most 2.22% among tested fact arms. Quick and Deep correctly applied the cost
gate at ten expected requests. Neither generated calibration evidence, so
the lookup was a miss. Reconsider defaults only after matched, repeated
quality and latency evidence on more than these two retrieval tasks.

## 6D.3 Windows loading and transfer boundary

Keep the locked inherited file handle, lazy tensors disabled and copy
loading as the incumbent. b13361 exposes load_mode on the FILE* API.
Windows maps the whole file and unmap_fragment does nothing. Charge
the entire rounded view in place of host weight payload for physical
planning. Retain the existing conservative private commit bound and
job limit. No feasibility discount for paging or sparse activation.

Never select b13361 MLOCK or MMAP_MLOCK. Its Windows retry changes
the process working-set limits. Only allow a separate explicit bounded
VirtualLock on an identified mapped view within the existing minimum,
with an unlocked fallback. No privilege adjustment. Keep CUDA no_host
for model weights after the failures in 010. Compare optional pageable
staging via the child-only b13361 GGML_CUDA_NO_PINNED switch and check
device capabilities. Do not infer pinning from requested host buffers.
Revisit on backend changes or independent evidence. See [022](docs/benchmarks/022-memory.md).

Keep ordinary staging and copy as the safe incumbent. Offer one change
at a time per leading eligible CPU/CUDA plan inside the existing
calibration limits. Make reuse mode-specific while preserving existing
copy histories. Require three comparable samples per arm, a separated
cost range and unchanged quality checks. Retain explicit MoE consent.
A missing optional capability can justify one rechecked pre-load return
to an eligible copy incumbent. Never retry after allocation failure,
output or cancellation. Only the exact parent mapping refusal lets the
benchmark advance past a resource rejection.

Stories mmap lowered observed peak private commit by 18 MiB. Three larger
mapping attempts failed preflight. Pageable CUDA staging saved 10-22 MiB
of sampled shared graphics usage but had mixed completion and generation
effects. Four equal-output pairs with one observation each cannot justify
a global loading change. Require repeated matched measurements including
pressure, startup and steady use before relaxing the policy.

## 6D.4 Package boundary

Use one ordered DLL catalog for inventory, package costs and worker loading.
Generate hashes from the pinned archive and module manifests. Check attributes
and sizes before ranking. Never treat this as integrity verification. A worker
must still retain verified handles before loading any module. CPU can reuse
the identical base files from either package. Show required DLL bytes separately
from archive sizes and planning reserves. No engine install or driver probing
on the passive inventory path. Revisit file lists and costs on every ABI update.

## 6D.4 Selection and recommendations

Use the installed DLL footprint as the startup verification proxy, since
each isolated worker hashes those bytes. Keep existing inference, context,
power and cost gates. Give distinct eligible APIs a place ahead of loading
variants in the bounded trial prefix. No permanent preference. Discovery
remains experimental even on a previously measured device. External
recommendations require reviewed task quality and matched repeated evidence
in addition to license and resource checks. Research records never rank.
An external plan cannot enter worker search. Revisit estimates with 6F data.

## 6D.4 Recovery boundary

Permit at most one fresh automatic retry for a failed GPU initialization
after package verification and before guard setup or model loading. Require
another eligible API, ordinary F16, same context, model and quality status
or better. Respect GPU-only and fixed-backend constraints. If the original
GPU budget contracts, try fewer layers first. Never transfer a reduced
budget to a different API as fresh headroom. Fail closed on tampering,
unclassified crashes, placement or cache mismatches, cancellation and
output. Static MoE has no cross-backend quality guarantee. Revisit only
with new parity and failure isolation evidence.

Final review also requires validated status for external packs. Matched
timings alone cannot authorize an experimental recommendation. Apply
the same dense F16 and quality rules if pre-delivery resource drift would
change APIs. The passive inventory now lists declared model, encoding
and cache profiles separately from actual device evidence.

## 6D.4 Completion evidence

Record the bounded Stories smoke in benchmark 023. The GPU-required
plan selected Vulkan. Worker first-token time was 1979 ms, above the
128-1024 ms estimate even before parent startup and verification.
Keep the estimate labeled uncertain and carry this case to 6F.
One sample with different GPU placements cannot establish a preferred API.

Keep NVML opt-in. Its median working set in the idle probe was 31.21 MiB
after 9.61 MiB at Windows discovery, above the 30 MiB target. Carry the
measurement and remaining startup and post-exit VRAM targets to 6E.
Synthetic recovery tests and live successful execution provide separate
evidence. Qualified fallback does not apply to runtime failures or
partially generated answers.

## 6E Telemetry lifetime

Benchmark 023 measured 31.21 MiB after in-process NVML. Keep Windows
budgets in the requesting process. Isolate optional parent NVML in a
one-shot child of the trusted executable using a restricted handle list,
a kill-on-close job and bounded wait. Keep in-flight inference sampling
inside the already isolated worker. Measure parent retention and temporary
tree footprint together. Revisit if process startup dominates repeated use.

## 6E Profile storage

Use one DPAPI-protected v4 file per configuration with up to three
matched observations. Separate stable PCI and hardware identity from
current boot LUID and operating conditions. Filter the workload and
executable before hashing a large model. Keep full SHA-256 binding on
hits and writes, and worker verification on every launch. Limit active
storage to 512 files. Refuse further growth rather than evict history.
Preserve v3 calibration separately and read only matching legacy records.
Never infer safety from saved free memory. Cross-process replacement
uses a short writer lock, a flushed staging file and atomic rename.

## 6E Measurement boundaries and production defaults

[024](docs/benchmarks/024-profiles.md) confirms the one-shot NVML policy.
The parent retained 9.95 MiB after the optional snapshot, down from
31.21 MiB. Sampled total working set reached 38.18 MiB during the call.
Keep passive startup as default. A live Windows probe alone took 1.64 s
on one launch. A resident helper would retain vendor cost between uses.

Restore only eligible trials and keep conservative operating-point
checks. Stories restored 13 observations in 5.58 ms with no measured
promotion. Explicit Qwen verification spent 3625 of 3626 ms on model
identity. Keep full SHA-256 even when expensive. File attributes alone
cannot establish identity. Revisit cross-launch reuse only with a
trustworthy way to detect content changes. Preserve exact legacy
bindings and require explicit replacement or removal. No automatic
downgrade or migration of unverifiable evidence.

For unmeasured Vulkan configurations, supersede the displayed cold
first-token and total bounds from 6D.4. Keep the heuristic for ranking.
The first b13361 Stories prompt took 1124 ms versus 1.18 ms resident.
Setup inside first use is unresolved. A fixed penalty would conflate
GPU state, driver, placement and pipeline work. Revisit finite bounds
with repeated, matched cold and resident traces across systems.

## 6F validation boundary, 22 December 2026

Freeze 4152b8e before collecting [025](docs/benchmarks/025-plan.md).
Use independent fixed arms and isolated histories. Keep b13361 suffix,
F16, worker checks and all 6D.4 recovery restrictions. Earlier external
servers cannot enforce the current worker caps. Reuse 015 as historical
evidence with its own settings. Repeating it under larger allowances or
pooling it with current measurements would misstate equivalence. Revisit
with enforceable matched limits and repeated quality-controlled results.

## 6F outcome, 22 December 2026

Keep the b13361 production policy and all authorization, verification,
fallback and opt-in boundaries unchanged. [025](docs/benchmarks/025-readiness.md)
selected CPU8 in all nine empty-store one-offs, matching the fastest
manual median. Only Deep met its rate target. Three compatible seeds
produced three different choices and slower median hit wall than Instant.
One GPU round favored CUDA8 on decode and CUDA23 on wall while all
automatic arms selected Vulkan23. A fixed CUDA preference, looser profile
admission or a reduced hash check would overfit these data or weaken trust.
Revisit with repeated fresh, quality-matched placements across power states
and positive end-to-end savings including lookup. Keep 025 out of future
unseen evaluations.

Begin integration only behind a structured request and event boundary
in 7A. Reuse planning and isolated workers. Console parsing or a permanent
worker would couple the GUI to diagnostic text or extend trust lifetimes
without an unload contract. The disposable parent test in 7e100b0
verified worker exit and fresh delivery. Repeat after changing ownership.
No release claim follows from a successful integration assessment.

## Pre-alpha source licensing and attribution

The owner selected [MIT](LICENSE) for Miqos-owned source code after
reviewing MIT and Apache-2.0. Third-party terms and notices still
apply to separately acquired components and models. See
[third-party notices](THIRD_PARTY_NOTICES.md) before bundling assets.
The owner approved the existing commit email attribution and retaining
the complete history for the pre-alpha source publication.
