# 025. Frozen inference core validation

22 December 2026. [Protocol](025-plan.md) committed at 59ff6fa before
measurement. Production 4152b8e, runner and idle counters fdf5599,
termination test 7e100b0. No production changes. Windows 11 x64 build
26300, MSVC 19.44.35230, SDK 10.0.26100.0, b13361 Release, Python 3.12.
i9-14900HX, 24 cores / 32 logical, 15.73 GiB RAM, Intel UHD plus RTX
4060 Laptop (8188 MiB reported by NVIDIA, 617.71), AC. No forced cache,
power or driver changes. Full CLI SHA-256
`690380269c930d56cda975d220dc6ce2340407a0312f8d9f361793431bfc6ea5`.

**Scope.** Two new prompts on familiar models and hardware. Independent
manual thread and API choices still use Miqos planning and verified workers.
They measure a small feasible set, without isolating raw engine overhead.
No discarded warm-ups. Weights were hashed before each collection invocation,
outside the timers. This warms files. Each measured delivery starts a new
process. Reference order, GPU wake, cache state and power can affect the
result. No retuning or importing reference data. For historical competitors
and the independent OLMoE holdout see the [assessment](../V1_CORE_READINESS.md).

## Stories15M Q4_0

Three rotated rounds, 24 launches including three explicit seeds. Context
128 (256 allocated), 24 prompt and 32 output tokens, F16 host KV, greedy,
1536 MiB RAM. All responses matched the first fixed arm by input count,
length and emitted text hash. No failures or fallbacks. Available RAM
7106–7145 MiB. Median [min, max]. Decode uses 31 intervals. Signed regret
uses the best complete manual median for each metric, here CPU8 for both.

| Arm | Decode tok/s | Rate regret | Wall ms | Wall regret |
|---|---:|---:|---:|---:|
| CPU4 | 3355 [3283,3368] | 7.82% | 136.39 [134.55,138.17] | 5.45% |
| CPU8 | 3640 [3151,4002] | 0 | 129.35 [127.94,140.60] | 0 |
| CPU23 | 915 [783,1376] | 74.86% | 160.79 [132.22,169.43] | 24.31% |
| Instant | 3041 [2595,3459] | 16.46% | 137.25 [130.28,141.87] | 6.11% |
| Quick | 3341 [3162,3783] | 8.21% | 138.54 [131.37,141.81] | 7.10% |
| Deep | 3548 [2833,3917] | 2.52% | 137.35 [130.56,144.20] | 6.19% |
| Forced seed | 3332 [3299,3799] | 8.46% | 1582.02 [1514.13,1582.34] | 1123.09% |
| Instant hit | 3256 [2789,3414] | 10.55% | 144.36 [142.93,157.56] | 11.61% |

Independent stage medians in ms. First starts at worker model load and
includes context and prefill. DLL verification is earlier. Search includes
lookup. Wall includes the whole process through exit. Never sum overlapping
columns. First is earlier than user-visible streaming through the supervisor.

| Arm | DLL verify | Load | Context | Prefill | First | Decode | Search |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU4 | 4.30 | 17.60 | 1.37 | 7.45 | 26.67 | 9.24 | — |
| CPU8 | 4.28 | 17.54 | 1.41 | 6.45 | 25.58 | 8.52 | — |
| CPU23 | 4.32 | 16.66 | 1.52 | 11.22 | 29.53 | 33.88 | — |
| Instant | 4.20 | 16.79 | 1.44 | 9.46 | 27.60 | 10.19 | 0.161 |
| Quick | 4.48 | 17.31 | 1.39 | 8.45 | 27.25 | 9.28 | 0.172 |
| Deep | 4.25 | 17.05 | 1.36 | 8.43 | 26.89 | 8.74 | 0.185 |
| Forced seed | 4.16 | 16.69 | 1.35 | 7.34 | 25.88 | 9.30 | 1451.98 |
| Instant hit | 4.28 | 16.51 | 1.37 | 11.39 | 26.17 | 9.52 | 3.141 |

All nine one-off choices used CPU8 copy with zero trials. The fastest
manual setting was selected every time. Only Deep met its rate target.
Same-setting ranges overlap. A millisecond changes this short rate
materially. No mode advantage follows. Instant prefill was about 2538
tok/s using median duration versus a displayed 8192–65536 heuristic.
The estimate missed even on a familiar CPU.

Each forced Deep seed ran 14 trials with zero reported invalid samples,
failures or retries. All three lookups restored 14 and ran zero trials.
Median lookup 3.053 ms. Seed and hit agreed within each pair, selecting
CPU8 copy, CPU8 mapped, then CPU4 copy. The latter two reported within-seed
objective improvements of 25.15% and 8.36%. Subsequent rates of 3414
and 3256 tok/s trailed the manual CPU8 median. The fastest hit wall
(142.93 ms) exceeded the slowest empty Instant (141.87 ms). With these
medians the roughly 1445 ms extra seed cost has no positive per-hit wall
saving to repay it. No extrapolated payback claim.

## Qwen2.5-Math-7B-Instruct Q4_K_M

Only the first of three short full rounds ran. One observation per arm,
7168/5632 MiB RAM/GPU, 7224–7329 MiB available RAM before launches. All
six used 28 blocks plus output, 4096 context, F16 device KV, 20 input
and 64 output tokens. Same raw greedy text digest, no fallback or failure.
The answer introduced the correct square formula but stopped before giving
1849. Matching truncated answers at the requested output limit do not
validate task quality. No three-round reference, scored regret or statistical
ranking. Timings in ms except the last column.

| Arm | DLL verify | Load | Context | Prefill | First | Decode | Search | Wall | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA8 | 1798 | 1262 | 12.9 | 163 | 1438 | 1272 | — | 7263 | 49.55 |
| CUDA23 | 423 | 2036 | 13.8 | 158 | 2208 | 1331 | — | 5028 | 47.33 |
| Vulkan8 | 12.3 | 4161 | 171.0 | 747 | 5079 | 1452 | — | 7435 | 43.39 |
| Instant | 8.4 | 3188 | 94.5 | 701 | 3983 | 1390 | 0.72 | 6019 | 45.32 |
| Quick | 9.2 | 2934 | 75.7 | 661 | 3671 | 1424 | 0.72 | 5730 | 44.25 |
| Deep | 8.5 | 2792 | 83.3 | 666 | 3541 | 1390 | 0.70 | 5562 | 45.31 |

All automatic deliveries chose Vulkan23, zero new trials, zero restored.
Instant reported unknown cold first and total, with 8–64 tok/s decode.
The one-off rates trailed CUDA8 and beat Vulkan8. CUDA23 had the shortest
wall despite much more verification. Power limits varied from 55.259 to
80 W, observed temperatures peaked at 58 C. The first CUDA hash took
over four times the second. Do not attribute the wall gap to threads alone.

## Footprint, idle and reuse

Worker maxima across deliveries in MiB. Separate maxima can occur at
different times. WS and private commit overlap. Predictions for host
residency exclude the separately reported shared allowance. The job
also budgets private commit including possible graphics backing.

| Group | WS | Private commit | Local | Shared | Sampled tree WS |
|---|---:|---:|---:|---:|---:|
| Stories | 40.79 | 53.52 | 0 | 0 | 234.73 |
| Qwen | 1176.89 | 5700.52 | 4576 | 88 | 1196.62 |

The largest CPU tree sample was during seed 2, across calibration and
delivery. The sampler records a sum without a per-PID breakdown. That
outlier remains unexplained. The test monitor samples at about 200 ms,
can miss a whole short-lived worker and double count shared pages.
Worker counters and tree samples measure different scopes. Qwen host,
local and shared estimates spanned 1216–1404, 5002–5133 and 128–304 MiB
respectively. Before worker exit after model destruction, local usage
was still 7.92–98 and shared 15.91–76 MiB. This cannot measure persistent
allocations attributable to an exited worker.

One run each of idle_benchmark and calibration_probe. One second settling
then 20 readings at 200 ms per phase, 4.08–4.14 s elapsed per window.
The code reports sorted sample 11 as the median. Min and max working
sets were equal within each window. All six windows showed 0.0000%
normalized CPU and zero process read/write/other transfer bytes. These
aggregate counters cannot distinguish disk and network or exclude
sporadic activity. The probe itself prints results after each window.

| Phase | WS MiB | Private MiB | Discovery ms |
|---|---:|---:|---:|
| Entry | 6.57 | 1.11 | — |
| Passive | 9.55 | 1.73 | 15.60 |
| Live Windows | 9.55 | 1.78 | 1634.57 |
| Windows plus helper, after exit | 9.83 | 1.81 | 510.30 |
| Separate probe before discovery | 7.34 | 1.34 | — |
| Same parent after worker exit | 10.69 | 2.00 | — |

The helper took 52.11 ms including 29.41 ms vendor time. Helper peak
28.25 MiB and faster internal sampling of the tree reached 38.08 MiB.
The resident test tree peaked at 68.14 MiB sampled. Idle holds make its
process wall unsuitable for comparisons. CPU8 loaded once in 17.98 ms
with 1.36 ms context setup and 4.53 ms worker dependency verification.
Same 24/32 token prompt, cleared KV between calls, identical output IDs.

| Request | Prefill ms | First ms | Decode ms | Worker total ms |
|---|---:|---:|---:|---:|
| First including load | 10.893 | 30.311 | 10.995 | 41.310 |
| Resident 1 | 1.563 | 1.674 | 7.823 | 9.500 |
| Resident 2 | 1.308 | 1.406 | 7.755 | 9.164 |

This is test-only session ownership. [024](024-profiles.md) remains the
production startup, identity and first Vulkan diagnostic.

## Reproduce or continue in PowerShell

From this checkout, same account, AC, other engines idle. Use the retained
Release files under `build/m6f/Release` and existing pinned packages and
fixtures. Use [build instructions](../V1_CORE_READINESS.md#reproduction)
on a clean copy with a new label. Preserve the original binaries, store,
runner files, line endings and plan for resume. Do not rebuild in an active
evidence tree. These commands use only Python standard library and local
files. Run each command separately and inspect refusals before proceeding.

```powershell
# Read-only trial checks. No inference.
python -B benchmarks/readiness.py cpu smoke025 --summary
python -B benchmarks/readiness.py idle smoke025 --summary
python -B benchmarks/readiness.py full smoke025 --summary

# Finish the remaining two full rounds in bounded chunks.
python -B -u benchmarks/readiness.py full smoke025 --max-new 6
python -B -u benchmarks/readiness.py full smoke025 --max-new 6

# New optional 18-launch suites. Repeat each command to resume.
python -B -u benchmarks/readiness.py cap standalone025 --max-new 6
python -B -u benchmarks/readiness.py long standalone025 --max-new 6
python -B benchmarks/readiness.py cap standalone025 --summary
python -B benchmarks/readiness.py long standalone025 --summary

# On a clean build only, use a fresh label to repeat CPU and idle.
python -B -u benchmarks/readiness.py cpu independent025 --max-new 2
python -B -u benchmarks/readiness.py cpu independent025
python -B -u benchmarks/readiness.py idle independent025
```

The [runner](../../benchmarks/readiness.py) serializes trials and writes
`build/m6f/runs/<label>/<suite>`. Check the sealed count, excluded rows
and partial arms. Summary verifies records against the saved manifest,
logs, memory sidecars and seed files. Collection also compares current
binary, runner, protocol, host identifiers and model digest. Verify driver
617.71 and AC separately before continuing. The manifest cannot establish
identical operating conditions. Use a new label after changes. Checksums
detect accidental edits, without authenticating a malicious replacement.
Ctrl+C can leave an unsealed log and private store. The next attempt gets
fresh names. Sealed failures stay closed. Reuse the exact command to
resume or omit `--max-new` to complete a suite. CPU stopped at two
then resumed with 22 new launches. All three summaries verified with
zero new launches. One-shot termination checks are separate from timing.

For additional OLMoE work use the original **021** instrumented executable
and schedule on a fresh label. This extends historical coverage only.
Keep the original `hold021` intact. No external server invocation here.

```powershell
$limits = @{ Model='.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
             RamMiB=7168; GpuMiB=5632; RestrictedMiB=2048 }
.\scripts\benchmark.ps1 -Suite moe-heldout -Run standalone021 -Rounds 1 -Requests 10 -MaxNew 3 @limits
.\scripts\benchmark.ps1 -Suite moe-heldout -Run standalone021 -Rounds 1 -Requests 10 @limits
.\scripts\benchmark.ps1 -Suite moe-heldout -Run standalone021 -Summary
```
