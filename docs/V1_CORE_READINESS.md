# Miqos V1 inference core readiness

**Milestone 6F · 22 December 2026 · Windows 11 x64 · production 4152b8e**

## Executive decision

| Gate | Verdict | Basis |
|---|---|---|
| Begin GUI integration | **Yes, with conditions** | Structured discovery, inspection, planning and profile data exist. Start 7A with the execution boundary below. Keep inference in the isolated worker. |
| Private alpha | **No for the intended non-technical audience** | Supervised CLI engineering trials are reasonable on the tested machine. Users still need a usable load, cancel, error and recovery flow, reviewed model choices and explicit quality warnings. |
| Public distribution | **No** | GUI, model management, packaging, licensing, installation, update and distribution checks remain open. No public speed or quality guarantee. |

The core ran dense CPU, CUDA and Vulkan requests within the observed limits.
Tests rejected damaged dependencies, unfit plans and overlong prompts.
A real CPU worker exited after abrupt parent termination. No confirmed P0
emerged. **No production code changed.** The largest remaining risks are
unverified task quality, command-oriented execution, cold GPU latency,
and a single hardware family. Keep static MoE and compressed KV experimental.
Keep passive startup, full integrity checks and one-request defaults.

[025 results and commands](benchmarks/025-readiness.md) cover 24 fresh CPU
deliveries, six full GPU deliveries and two diagnostics. There is no general
speed advantage over default Ollama, no demonstrated wall-time payback for
calibration and no evidence for promoting a preferred GPU API. Live hardware
discovery missed one second again. Short unloaded RAM and CPU windows met
their targets. Persistent GPU overhead and idle network activity still need
attribution.

## What was checked

The [specification](../SPECIFICATION.md) is the contract. The review traced
`CMakeLists.txt` and `cmake/llama.cmake` through the implementation and
exercised those binaries. `miqos_core` links DXGI, DXCore, GDI32 and PowrProf.
`miqos_execution` adds BCrypt and, with the pinned SDK, the adapter, tuning,
history and Crypt32. b13361 DLLs load in the worker after verification.
The CLI links execution. Probe-only resident requests, forced replay and idle
instrumentation are separate test targets. The clean offline build omitted
the adapter. An installed SDK, an enumerated GPU and a successful delivery
are three different levels of evidence.

Evidence spans the i9-14900HX laptop, 15.73 GiB usable RAM, Intel UHD
discovery, RTX 4060 Laptop 8 GB, driver 617.71, AC. Stories15M Q4_0
is a small completion fixture. Qwen2.5-Math-7B-Instruct Q4_K_M provides
dense math and long-input examples. OLMoE-1B-7B-0924-Instruct Q4_K_M
provides historical real MoE coverage. Only the first two had new real
deliveries. No AMD, Intel GPU inference, second discrete GPU, battery,
physical reboot, alternate driver, independent machine or larger-than-VRAM
expert model claim.

## Requirements traceability

Each row classifies its stated scope. **V** = Implemented and empirically
verified. **L** = Implemented with limited validation. **E** = Experimental
and opt-in. **P** = Partially implemented. **M** = Missing within V1 scope.
**D** = Explicitly deferred beyond V1. V applies only to the measured
boundary. Backend compatibility labels in the product remain experimental.
Bare implementation filenames refer to `src/`, public headers to `include/`.
Test names are CTest cases or source files. Evidence numbers resolve in
the benchmark review below.

| Contract or capability | State | Implementation and boundary | Checks and evidence |
|---|:---:|---|---|
| On-demand hardware discovery, partial GPU failures | V | `src/hardware.cpp`, `gpu_dxgi.cpp`, `gpu_nvml.cpp`, `execution.cpp::parent_snapshot`. Topology, ISA, power, RAM, LUID, local/shared budgets and optional isolated telemetry | `profile.live`, `profile.gpu_fallback`, `profile.nvml_fallback`, [003](benchmarks/003-memory-budgets.md), 024–025 |
| Authorization, extra reserves, responsiveness, core limits | V | `include/budget.hpp`, `src/budget.cpp`, `recommend.cpp`, `main.cpp`. Zero default caps, separate margins and live spendable bytes, one adapter | `resources.budgets`, `planning.no_authorization`, `planning.no_fit`, `cli.overflow`, 015, 025 |
| GGUF directory, tensor inventory and explicit shard inspection | V | `src/gguf.cpp`, `inspect_cli.cpp`. Bounded directory and ranges, layout notes. Shards are planning only | `gguf.reader`, `gguf.invalid`, `moe.shards`, [005](benchmarks/005-gguf.md), [006](benchmarks/006-real-gguf.md), 018 |
| Task-aware ranking, local license and quality filter | P | `src/placement.cpp::analyze` and `task_evidence`, `recommend.cpp`. Label matching, MIT/Apache declarations and a digest-specific Stories exception. Metadata and bits cannot establish a quality floor | `planning.policy`, `optimizer.integration`, [007](benchmarks/007-planning.md), 017, 021 |
| Select a weight quantization | P | `placement.cpp` minimum tensor precision and `recommend.cpp` ranking across supplied variants. No quality-calibrated catalog, conversion or automatic acquisition. Run accepts one model | `gguf.fixture`, `planning.policy`, 005–007 |
| Backend inventory, availability and selection | L | `src/packages.cpp`, `backends.cpp`, `vulkan_probe.cpp`, `execution.cpp`, `optimizer.cpp`. Provisional CPU/Vulkan/CUDA eligibility, worker confirmation | `backend.inventory`, `optimizer.policy`, `execution.isolation`, 023, 025 |
| Dense host and GPU placement, layers, KV location | V | `placement.cpp`, `recommend.cpp`, `llama_adapter.cpp`. Single sequence, one discrete adapter, transformer suffix plus output. Limited per-tensor observability for dense plans | `planning.qwen_cuda`, `execution.stories`, [010](benchmarks/010-integrity.md), [011](benchmarks/011-calibration.md), 015, 025 |
| MoE allocation and execution | E | `src/moe_audit.hpp`, `placement.cpp`, `llama_adapter.cpp`. Explicit single-file static CPU/CUDA, optional CPU expert prefix. Numerical and quality differences remain | `moe.synthetic`, `moe.capacity`, `moe.worker.*`, `moe.auto.*`, 018–021 |
| Ordinary F16 KV and context capacity estimation | L | `include/cache.hpp`, `placement.cpp::cache_storage`, `optimizer.cpp::generate`, `tuning.cpp`. Counts reply room, aligned storage and buffers. Capacity is a memory estimate | `planning.policy`, `optimizer.integration`, `execution.rejections`, 017, 025 |
| Compressed or alternate KV selection | E | `backends.cpp`, `recommend.cpp`, `execution.cpp::validate`, `llama_adapter.cpp`. Consent, geometry, device and flash gates. Q4 keys excluded in production | `optimizer.integration`, `benchmarks/test_kv.py`, 017 |
| Instant selection | L | `src/optimizer.cpp::predict`, `generate`, `search` and `tuning.cpp`. May restore history, no new measurements | `optimizer.policy`, `optimizer.integration`, 015, 024–025 |
| Quick calibration | L | Same search with cost gate, up to three comparison candidates and seven attempts. Zero trials can be correct | `optimizer.policy`, `optimizer.integration`, 014–016, 025 |
| Deep calibration | L | Same search with up to eight comparison candidates and 14 attempts. Explicit recalibration can spend the budget | `optimizer.policy`, `profiles.store`, 016, 024–025 |
| Persistent calibration and profile management | V | `src/history.cpp`, `include/profiles.hpp`. Current-user protected v4, keyed observations, separate legacy reads, inspection, deletion, recalibration. Real reuse proved on CPU | `profiles.store`, `tests/profile_store_test.cpp`, 016, 024–025 |
| Resident and commit accounting, copy load, cleanup | L | `src/llama_runtime.hpp::Guard`, `execution.cpp::supervise`, `llama_adapter.cpp`. Live checks and job ceiling, sampled GPU enforcement | `resources.budgets`, `execution.isolation`, 015, 022, 025 |
| Mapped loading, bounded locking and pageable transfers | E | `src/model_view.hpp`, `optimizer.cpp::loading_need`, `llama_adapter.cpp`. Copy incumbent, measured alternatives or explicit request, no speculative RAM credit | `loading.mapped`, `loading.reject`, `loading.runner`, 022, 025 |
| Dependency integrity and local execution | V | `cmake/llama.cmake`, `cmake/*b13361.sha256`, `packages.cpp`, `llama_runtime.hpp::Modules`. Header hashes, explicit DLL list, locked SHA-256 verification each worker | `execution.rejections`, 010–011, 023, 025 |
| Runtime safety, input bounds, no silent context cut | L | `execution.cpp`, `src/session.hpp`, `llama_adapter.cpp`. Locked local model, bounded prompt/output, actual tokenization, process job. Native parser trust remains | `gguf.reader`, `execution.rejections`, `optimizer.integration`, 017, 025 |
| Failure recovery and bounded fallback | L | `execution.cpp`, `optimizer.cpp::backend_fallback`, `tuning.cpp`. Explicit exclusions, fresh checks, narrowly classified retries | `execution.isolation`, `optimizer.policy`, 023. No real driver-failure recovery rate |
| Cancellation, teardown and parent loss | V | `execution.cpp::supervise`, `llama_adapter.cpp`. Stop token, console interrupt, job close, scoped handles and model cleanup | `execution.isolation`, `benchmarks/termination.py`, 025. Live parent loss checked on CPU |
| Lightweight operation | P | `hardware.cpp`, `execution.cpp` one-shot telemetry, `benchmarks/idle.hpp`. Live discovery misses, attribution gaps below | `cli.smoke`, 023–025 |
| External engine recommendations | P | `include/recommend.hpp`, `recommend.cpp` gate external records. Default `backends.cpp` has a Strata descriptor and no qualifying pack. No launch path | `tests/recommend_test.cpp` synthetic positive and negative cases, 007, 023 |
| Explain choices, estimates, uncertainty and recovery | P | `src/explain.cpp`, `tuning.cpp` and `main.cpp`. Useful trade-offs and refusals coexist with generic exceptions and console-only detail | `planning.policy`, `optimizer.integration`, 023–025 and negative checks below |
| Reusable C++20 GUI integration surface | P | `include/{hardware,gguf,budget,recommend,optimizer,packages,profiles,execution}.hpp`. Most data structures reusable, execution owns the console | Both library builds, `execution.isolation`, `profiles.store` and interface audit below |
| GUI load progress, asynchronous delivery, structured stream and explicit unload | M | `execution.hpp::run` is synchronous, outputs through `execution.cpp`. No supported GUI event/session API | Test probe alone demonstrates resident calls, 015, 024–025. 7A pending |
| Managed catalog, consent-based downloads, installer and distribution | M | `scripts/fetch-llama.ps1` is an owner tool. No consumer flows or installed application verified | Package inventory only, 023. 7B–7C pending |
| Dynamic expert routing research, new KV algorithms and backend research integrations | D | Outside the [V1 freeze](../ROADMAP.md). See [research backlog](../RESEARCH_BACKLOG.md) | No V1 acceptance credit |

## Independent correctness and recovery review

### Accounting, size safety and placement

* `budget_resources` clamps availability and subtracts reserves and margins
  before applying caps. `Resources::fits` rejects unknown or duplicate
  adapter identities and checks remaining bytes before subtraction. Discrete
  non-local memory draws from both combined GPU allowance and RAM. Integrated
  local memory draws from the shared host allowance. There is no pooling.
  Host and GPU backing in the separate commit test is conservative. Adding
  private commit to working set would double count. User caps protect the
  worker as documented. Parent, helper and other system processes remain
  outside the per-worker job.
* Checked GGUF ranges, count limits and checked placement add/multiply
  operations reject unsupported inventory or overflow. KV rounds to 256
  cells and accounts for key/value rows, rotation and host tables. The
  model view replaces host weight payload with the rounded full file.
  Peak observations can only raise requirements. No confirmed omitted or
  duplicated allocation in the reviewed cases. Kernel, driver and scratch
  costs remain estimates. No proof for arbitrary malformed native inputs.
* The adapter bounds prompt bytes before narrowing, context to 1,048,576,
  output to 2048 and layers to 256. A model's own context can be smaller.
  It tokenizes into context minus reply space and rejects overflow. The
  planner estimates token count from bytes. A request can pass
  estimation then fail safely. A reply hitting its requested output limit
  may be incomplete, as in 025. No silent reduction of required context
  was observed.
* For b13361 the input embedding stays on host and offload includes output
  after the suffix of transformer blocks. CUDA uses `no_host`. Selected
  PCI, device and LUID are rechecked. The MoE observer checks actual tensor
  buffers and CPU expert overrides. For ordinary dense F16, a GPU peak and
  backend/device checks do not prove every tensor location. Batch/thread
  confirmation is conditional for default deliveries. Independent buffer
  traces and test probes give stronger evidence on the tested shapes.

### Trust, stale measurements and cleanup

* `open_history` filters workload and executable before full model hashing
  where possible. A candidate also binds device/driver, cache, placement,
  loading, threads, prompt digest, context and policy. Protected v4 records
  expire after seven days, hold at most three samples per configuration
  and stop growing at 512 files. Power or temperature drift can exclude
  evidence or retain only a cost hint. Fresh fit and sample peaks still
  apply. A new boot LUID was simulated. No physical reboot was tested.
* Parent and worker both check budgets. The worker refreshes after backend
  initialization, enforces private commit via the job, checks working set
  plus graphics use and samples roughly every 20 ms. Sampling cannot
  guarantee capture of between-sample spikes. The parent passes a read-only
  model handle. Module presence and size are only screening. Every worker
  verifies the pinned set before explicit loading. Ordinary arbitrary
  GGUF files have no automatic proof of origin. Profile identity hashing
  establishes content equality. Publisher trust needs separate evidence.
* Only eligible automatic dense F16 plans can switch APIs once after a
  classified GPU initialization failure. A known GPU contraction favors
  fewer blocks on the same device first. The optional loading-mode refusal
  has a separate narrow copy recovery path. No retries after tampering,
  partial output, cancellation, unclassified failure or pressure during
  generation. `--backend cuda` limits the GPU API while CPU can remain
  eligible in initial selection. `--require-gpu` excludes CPU. The GUI
  must distinguish those preferences. No silent API switch was observed.
* Restricted inherited handles, suspended start inside a kill-on-close
  job, bounded shared output, control-character filtering and explicit
  worker completion reduce failure impact. The supervisor signals stop
  and allows three seconds before forced job shutdown on ordinary hangs.
  A trial deadline has its own termination path. Driver modules are kept
  until worker exit. The job limits resources and process lifetime. Review
  distribution trust, model origin and package write permissions before
  accepting unreviewed downloads.

### Failure evidence

| Scenario | Exercised result and remaining limitation |
|---|---|
| Missing model and invalid metadata | Fresh Release `run` returned 1 for absent GGUF and non-GGUF input. Missing magic was identified. Missing file returned only “Windows handle unavailable, error 2”. Recoverable, poor guidance. `gguf.reader` adds malformed and overflow fixtures. |
| Corrupted or missing dependencies | `tests/rejections.cmake` used copies and an equal-length fake libomp. SHA mismatch or missing package stopped execution before generation. Original packages untouched. |
| Unsupported hardware or configuration | `profile.gpu_fallback`, `profile.nvml_fallback` and synthetic backend cases retained useful CPU information. GPU required with zero authorization refused. Q4 keys rejected with reason. No physical unsupported-CPU test. |
| Insufficient or changing memory | A 1 MiB RAM request refused before loading. Budget tests cover unknown, shared, shrinking and duplicate-device cases. Supervisor fixtures distinguish reduced pre-load cap from runtime failure. No induced exhaustion. |
| Invalid profiles and interrupted writes | `profiles.store` covers changed driver, ISA, AC, availability, cap, model, context and objective, corrupt, obsolete and stale data, stray pending file, explicit replace/remove/clear and legacy preservation. Simulated interrupted staging, no power cut. |
| Initialization, inference and cancellation | `tests/execution_test.cpp` exercises classified initialization failures, crash, missing completion, invalid output boundary, cooperative and hung cancellation, trial timeout and successful relaunch. Real oversized token input fails after loading. Driver hangs and actual GPU cancellation under pressure remain untested. |
| Repeated load/unload and unexpected application termination | 30 completed cold deliveries plus private trials. `benchmarks/termination.py` terminated only its disposable probe parent after request three while the CPU worker was alive. The worker handle signaled within 3 s and a fresh 24/32-token delivery succeeded. No long leak soak or forced GPU teardown test. |

Evidence in `build/m6f` includes `negative-*.log`, `termination.log`,
`termination-*/` and both user LastTest copies. Errors often reach callers
through exceptions or formatted strings. Recovery is technically possible
in these cases. The non-technical recovery experience remains unfinished.

## Performance and applicability of prior evidence

All results are local to their protocol. No pooling across revisions.
For this assessment the saved row checksums and linked logs were checked
for 347 cold launches and 21 resident sessions in 015, 17 jobs in 021
and all 15 pilot024 launches. The latter two also checked their saved
memory sidecars. Other historical rows below use the documented experiments
as scoped evidence. No reference measurements were fed to the optimizer.

| Evidence | What still applies | Limit on transfer |
|---|---|---|
| [013](benchmarks/013-validation.md) | Cold versus resident timing and calibration overhead. Short Stories Instant regret 74.13%, Quick search 687 ms | Development data after 014. Obsolete thread and GPU ranking |
| [014](benchmarks/014-adaptive.md) | Short Quick search fell to 0.15 ms and wall from 817 to 138 ms on that workload | Same development prompts, no independent validation |
| [015](benchmarks/015-heldout.md) | Frozen independent cold, split, repeated and resident comparisons below | Held out for that revision. Later policy and profile changes, older 8192/7000 MiB full cold limits |
| [016](benchmarks/016-reliability.md) | GPU power/thermal drift can prevent saving or promotion. Partial Qwen reuse cost 2477 ms | v3 diagnostics, no v4 hit or break-even guarantee |
| [017](benchmarks/017-kv.md) | 25 launches, 4K Qwen Q8/Q4 saved 130.81 MiB including device rotations. Q4 keys failed quality checks. All seven arithmetic arms failed the first-number gate | Specific device/geometry, no quality equivalence. Larger contexts synthetic |
| [018](benchmarks/018-moe.md) | Synthetic layouts, routing, budget and shard checks | No real throughput or accuracy |
| [019](benchmarks/019-moe-execution.md) | Seven static OLMoE trials verified placement under caps, answers differed | Manual smoke, insufficient for automatic default |
| [020](benchmarks/020-moe-auto.md) | Eleven direct controls and three Instant budgets, numerical and retrieval divergence | Development evidence. Same placement and cross-placement quality are different tests |
| [021](benchmarks/021-moe-validation.md) | Independent two-prompt OLMoE smoke, same-placement direct replay matched 208/208 forced choices | One run per cell, exact compliance 0/17, older optimizer. Remaining suite pending |
| [022](benchmarks/022-memory.md) | Four matched pairs. Stories mapping saved 18 MiB peak private commit. Pageable transfer effects mixed | Three larger mappings refused. No general loading change or live locking verdict |
| [023](benchmarks/023-backends.md) | Successful CPU/CUDA/Vulkan smoke and provisional package checks, 1979 ms Vulkan first versus 128–1024 estimate | Different placements. Old in-process NVML footprint and finite unmeasured Vulkan bounds superseded |
| [024](benchmarks/024-profiles.md) | Production-equivalent startup, helper, v4 reuse, hash and first-use evidence | Tiny samples, Qwen explicit identity miss, no Qwen v4 hit or reboot |
| [025](benchmarks/025-readiness.md) | Frozen production, new prompts and live limits. CPU three rounds and one GPU round, resident CPU diagnostic | Same host and models. No new external server, restricted or long run. No task-quality certification |

### Regret, stability and cost

Rate regret is 100 × (1 − selected median decode / best eligible manual
median decode). The wall comparison uses the fastest manual wall instead.
The reference set is finite. Targets guide engineering and apply only to
comparable, complete arms. Output equality screens numerical comparability.
It cannot prove task accuracy.

| Mode | Rate target | 015 median regret and cases meeting target | Fresh 025 Stories regret | 025 wall regret |
|---|---:|---:|---:|---:|
| Instant | ≤15% | 6.10%, 4/5 | 16.46% | 6.11% |
| Quick | ≤8% | 7.73%, 3/5 | 8.21% | 7.10% |
| Deep | ≤3% | 7.31%, 2/5 | 2.52% | 6.19% |
| Instant with compatible history | ≤3% | 4.14%, 0/2, third case missed | 10.55% | 11.61% |

* **CPU.** All nine fresh unseeded choices matched CPU8, the fastest
  manual median at 3640 tok/s. All skipped calibration. The ranges overlap
  on this short 31-interval decode, so the measured target misses cannot
  be assigned to a configuration error. Instant prefill missed its heuristic.
  Three explicit seeds restored 14 samples apiece. CPU8 copy, CPU8 mapped
  and CPU4 copy each won one search. Three different settings under
  nominally identical conditions weaken confidence in stable promotion.
  Median seed search 1452 ms, hit lookup 3.05 ms. Hit wall 144.36 ms
  versus empty Instant 137.25. No positive wall saving to amortize.
  Historical 015 also found no demonstrated break-even through 25 requests.
* **Dense GPU.** Six successful 025 deliveries, identical raw output,
  zero fallbacks. CUDA8 decoded fastest at 49.55 tok/s, CUDA23 finished
  fastest at 5028 ms. Automatic modes chose Vulkan23 at 44.25–45.32 tok/s
  and 5562–6019 ms. First-use order and power varied. No scored GPU regret
  after one round. The answer ended at the output cap before the numeric
  result. The best quality-qualified configuration remains unknown.
  Historically 015 at 3500 MiB GPU had 15/15 matching partial runs,
  15 blocks plus output and host KV. Instant/Quick/Deep regret was
  13.09/9.73/7.46% against CUDA8. It used 8192 MiB authorized RAM.
* **Experimental MoE.** In 021 under 3500 MiB, conventional offload
  decoded 67.6 tok/s, the manual expert split 104.9 and Instant 102.6.
  At 2048 the respective rates were 50.6, 51.8 and 60.6. At 5632 Instant
  reached 218.5 against direct full 219.1. CPU had lower first latency
  than those GPU examples. Instant semantic regret on the factual task
  reached 2.22% at worst, but estimated speedups missed by 13–63%.
  First-line content passed 17/17 while exact compliance failed 17/17.
  Threads and KV placement can differ. No strict quality winner. Keep
  explicit consent and reject promotion on changed outputs.
* **Failure frequency.** New cold delivery failures 0/30 and fallbacks
  0/30. All 42 forced seed trials were recorded with zero reported
  failures or retries. No measured GPU profile hit in 025. In 015 there
  were 345 comparable launches, one earlier-optimizer failure and one
  intended refusal. Successful primary runs cannot establish a live
  fallback success rate. Synthetic failures remain separate.

### Competitive comparison

[015 resident](benchmarks/015-heldout.md#resident-qwen) is the strongest
existing common Qwen comparison. Three rounds per arm, preload, one
discarded warm-up, cleared KV, 4096 context, full offload, F16 device KV,
128/128 batch and flash off for matched arms. Raw greedy outputs matched,
80 outputs per request. Ledger used 1314 inputs and Ask 23. Medians below.
Probe TTFT is internal and server TTFT is streamed client time. These
boundaries differ. Loading and session setup are outside these requests.

| Arm | Ledger prefill tok/s | Ledger decode tok/s | Ledger TTFT / total ms | Ask decode tok/s | Ask TTFT / total ms |
|---|---:|---:|---:|---:|---:|
| Miqos fixed CUDA8 probe | 1826 | 46.54 | 721 / 2418 | 50.20 | 27 / 1601 |
| Miqos fixed Vulkan8 probe | 1532 | 46.23 | 863 / 2572 | 50.36 | 42 / 1611 |
| Direct llama.cpp CUDA8 | 1820 | 47.09 | 749 / 2427 | 49.76 | 76 / 1656 |
| Direct llama.cpp Vulkan8 | 1564 | 45.04 | 865 / 2759 | 49.46 | 98 / 1690 |
| Controlled Ollama 0.40.21 | 78 | 35.22 | 16864 / 19138 | 50.20 | 78 / 1652 |
| Default Ollama, non-equivalent | — | 49.99 | 567 / 2157 | 51.95 | 67 / 1596 |

Direct CUDA and the fixed probe were close. Controlled Ollama lost
substantially on long input and tied CUDA8 probe decode on Ask. Default
Ollama was faster on several descriptive metrics but used a template,
cached prefix, native sampler, different tokens and answers, CUDA16,
512/512 and auto flash. No matched win against default Ollama. These
servers lack the present worker guard. No new unmanaged competitor ran.
The probe cannot establish resident delivery or its latency in the shipping
CLI. The new long-input/128-output and restricted matrices remain unrun.

## Lightweight targets

| Goal | Observation | Verdict |
|---|---|---|
| Core idle RAM <30 MiB | 025 passive/live 9.55, post-helper 9.83, separate parent after three requests and unload 10.69 MiB | Met in short core probes |
| Idle CPU <0.5% | Normalized process time rounded to 0.0000% in six 025 settled windows | Met at probe resolution |
| Persistent unloaded VRAM approximately zero | 024 reporting process zero local/shared and unchanged 4/4 MiB device readings. 025 still-live workers retained 7.92–98 local and 15.91–76 shared MiB after model destruction | Inconclusive after process exit. Need driver attribution and longer observation |
| Startup <2 s | 024 first observed passive CLI lifetime 28.96 ms, repeats 28.55 and 25.11 ms | CLI proxy met. Reboot-cold and GUI usability pending |
| Hardware profiling <1 s | 025 passive 15.60 ms, first Windows live 1634.57 ms, later Windows plus NVML 510.30 ms | Passive met. Live missed, consistent with 024 |
| Negligible idle disk and network | Zero process read, write and other transfer bytes in all six 025 windows | Encouraging short proxy. No independent network or long disk trace |
| GUI plus core ideally <100 MiB, installer <50 MB | No GUI or installer | Pending 7A and 7C |

025 settled for one second then took 20 samples at 200 ms per phase.
During optional telemetry the helper peaked at 28.25 MiB and the tree
reached 38.08 MiB. A separate 200 ms process-tree monitor sampled peaks
of 234.73 MiB during a Stories seed and 1196.62 MiB on Qwen. The CPU
outlier lacks per-process attribution. Aggregates can count shared pages
twice and miss short peaks. See [stage timings, memory and limitations](benchmarks/025-readiness.md).

**Identity cost.** In 024, 3625 of 3626 ms lookup and about 87% of
4166 ms process wall went to a requested Qwen identity check on a miss.
It ran no inference. That one cost alone exceeds two seconds and is
comparable to a substantial part of a short cold delivery. Passive startup
avoids it. A fresh unrelated store in 025
Instant had no model hash inside lookup. Matching records, writes,
fixture rules and explicit verification still require trustworthy identity.
At that measured cost a hypothetical single trusted lifetime of ten
requests would spread one model hash to about 363 ms per request. This
is arithmetic only. A new CLI launch cannot assume the prior lock.

In the 025 CPU test worker, first/next/next requests took 41.31/9.50/9.16 ms
with identical IDs. 024 Vulkan first versus resident prefill was
1124 versus 1.18 ms. Reuse can amortize work while the same verified
handles and worker live. No Qwen v4 hit cost, production resident session
or safe cross-launch shortcut was demonstrated. Keep model identity and
per-worker DLL verification intact.

## 7A integration requirements

| Surface | Available now | Work within 7A |
|---|---|---|
| Hardware and preferences | `HardwareResult`, `ResourcePolicy`, `budget_resources` and `planning::Request` carry topology, warnings, caps, reserves, context and priority | Show passive snapshot first. Expose defaults, unknown versus zero, freshness, GPU wake consent and recheck before launch |
| Model metadata and recommendations | `gguf::inspect`, `inspect_shards`, `planning::recommend`, `Report` and `explain` | Share multi-input inspection, skipped-input reasons, inventory bound, proof collection and sorting between callers. Identify planning-only shard/backend choices |
| Backend availability and packages | `packages`, `inspect_package`, `cuda_candidates` and `probe_vulkan` | Expose resolved package locations, missing files, supported methods, verification status and device exclusions together. Explain GPU preferred versus required |
| Loading and optimization progress | `optimization::Space`, `Decision` and `Control` expose policy information. Execution and timing details are printed | Surface phase changes, candidate counts, elapsed/budget, reuse and stop reason. Use indeterminate progress when the backend supplies no fraction |
| Asynchronous inference and streaming | `execution::run` blocks and returns an integer. Supervisor drains shared bytes to stdout | Run off the UI thread. Deliver ordered events, UTF-8 across chunk boundaries, partial output and one terminal result. Serialize ownership of a request |
| Cancellation and unloading | Stop token, console handler, job, scoped cleanup and worker exit | Remove console ownership from the reusable call. Cover stop during verification, search, load and generation. Wait for confirmed child exit on cancel or window close. Show unloaded only after cleanup |
| Profiles | `list_profiles`, `remove_profile`, `ProfileInfo` and execution options | Expose check, stale/incompatible reasons, recalibrate, clear confirmation and partial failures as data. Keep protected records local |
| Errors and explanations | Hardware and GGUF errors, rejection reasons, `explain` and diagnostic strings | Preserve stage, original domain/code, safe next action, confidence and estimate versus measured status. Surface failures without requiring stdout scraping |

**CLI logic to extract.** `src/main.cpp::parse_options` mixes parsing
with default mode choice, cache and MoE consent, incompatible-option
checks, automatic/manual selection, request horizons, responsiveness and
GPU probing. `show_recommendations` assembles input inventory and evidence.
`wmain` dispatches private worker and telemetry entry points. A future GUI
executable needs those entry points or an explicitly trusted worker host
because the supervisor launches its own executable. `execution.cpp` owns
package resolution and console output. `tuning.cpp` prints capacity,
forecast, progress, fallback and final selection. `history.cpp::profile_command`
mixes management and formatting. Keep presentation and argument parsing
in the CLI. Share validation and execution outcomes across both clients.

**First 7A action, after authorization.** Define a typed single-request
contract around the existing worker, with shared request validation,
phase/stream events, cancellation, terminal error and cleanup acknowledgement.
Drive it first from the CLI and a test consumer. Require equivalent
plans and refusals, ordered output, exactly one completion and no surviving
child after close. Keep one-worker-per-delivery semantics for this step.
No GUI or persistent service was implemented in 6F.

## Open issues and release gates

| Priority | Finding | Closure evidence |
|---|---|---|
| P0 · critical correctness, security or safety | None confirmed in the bounded review. No safety fix or before/after comparison required | Reopen on a reproducible cap, trust, cleanup or silent-quality violation |
| P1 · essential V1 | Execution is coupled to console state. Missing-file error 2, generic failures and weak progress are unsuitable for self-service | 7A shared execution contract, actionable errors, cancel/close tests and usable interface |
| P1 | Labels and weight bits cannot demonstrate task quality. 017 arithmetic failures, 021 contradictions and 025 incomplete math answer limit claims | 7A warnings and conservative eligibility. 7B reviewed local model provenance, license, task labels and acceptance examples. Keep unqualified features opt-in |
| P1 | No managed acquisition, GUI alpha workflow, installer or verified redistribution package. The owner has since selected [MIT](../LICENSE) for Miqos-owned source code | 7B consent and integrity checks. 7C third-party redistribution review, clean install, update, uninstall, distribution and representative user tests |
| P2 · important after integration | Live profiling exceeds one second, profile hashes can dominate latency, cold estimates miss, history winners vary | Keep optional work off startup. Recheck launch-to-usable, long idle, GPU attribution and tree outlier in the integrated app |
| P2 | Sparse hardware, limited dense placement confirmation and incomplete comparative evidence | Check supported hardware and failure states before advertising them. Finish bounded suites if needed for performance claims. No new recommendations from absent external evidence |
| P3 · optional or research | Dynamic expert caching, SSD staging, TurboQuant and additional experimental engines | Existing post-release backlog. No V1 dependency |

Shipping exclusions include integrated or pooled GPU execution,
multi-sequence serving, arbitrary architectures, shard execution, dynamic
expert offload, Q4 keys, automatic external engine execution and unbounded
long-context claims. No external recommendation is currently backed by
a qualifying shipping pack. No new milestone is required.

## Reproduction

Retain `build/m6f` and all older trees on the evidence machine. These
build commands are for a **clean copy** with the same already acquired
b13361 packages under `build/engine-b13361` and `build/engine-b13361-cuda`,
Stories under `build` and the existing Qwen blob in the user store. Run
as the normal Windows account for DPAPI. The test build never downloads.

```powershell
$vs = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools"
$env:Path = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$env:Path"
$d = 'build/m6f'
if (Test-Path $d) { throw 'Use a clean checkout. Preserve existing evidence.' }
$stories = (Resolve-Path 'build/stories15M-q4_0.gguf').Path
$qwen = Join-Path $HOME '.ollama/models/blobs/sha256-7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091'
cmake -S . -B $d -G 'Visual Studio 17 2022' -A x64 "-DMIQOS_STORIES:FILEPATH=$stories" "-DMIQOS_QWEN:FILEPATH=$qwen"
if ($LASTEXITCODE) { throw 'Configure failed' }
foreach ($cfg in 'Release','Debug') {
    cmake --build $d --config $cfg --parallel 3
    if ($LASTEXITCODE) { throw 'Build failed' }
    ctest --test-dir $d -C $cfg --output-on-failure --no-tests=error
    $code = $LASTEXITCODE
    Copy-Item "$d/Testing/Temporary/LastTest.log" "$d/$cfg-LastTest.log"
    if ($code) { throw 'CTest failed' }
}
python -B -m unittest discover -s benchmarks -p 'test_*.py'
python -B benchmarks/termination.py
```

Use [025 PowerShell commands](benchmarks/025-readiness.md#reproduce-or-continue-in-powershell)
for read-only summaries and standalone collection. Use a new run label
on a new build. **Pending** are 12/18 full cases, 18/18 restricted,
18/18 long and the broader 021 schedule. No new Ollama or direct server
suite was attempted.

### Regression evidence

* Current-user b13361 Release **49/49** (12.08 s) and Debug **49/49**
  (11.67 s), `build/m6f/{Release,Debug}-user-test.log` and corresponding
  LastTest copies. Earlier sandbox Release **48/49**, `h.save` failed in
  `profiles.store`. Retained `Release-test.log` and `sandbox-LastTest.log`.
  Same binaries passed with current-user DPAPI. No weaker storage path.
* Python **21/21** including runner schedule, missing rows, manifest
  mismatch, log, memory and seed tampering. See `offline-all.log`.
* Independent `git archive` of fdf5599 under `build/m6f/archive`
  excluded owner edits. Fresh x64 Release `-DMIQOS_LLAMA=OFF` passed
  **30/30** in 10.65 s. A second Release build with `-DBUILD_TESTING=OFF`
  and explicit existing `MIQOS_LLAMA_DIR` delivered five input and eight
  output tokens on Stories. See `offline-test.log`, `engine-build.log`
  and `clean-cli.log`. This verifies source isolation on one machine.
  A clean install without development tools is still pending.
