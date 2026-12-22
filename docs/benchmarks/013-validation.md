# 013 · Independent optimizer validation

Frozen at df9d4c3 against d7cfd4f on the [012 laptop](012-optimizer.md).
See [matrix, eligibility and rules](013-plan.md). The optimizer, execution
policy and engine files were unchanged. Three seeded rounds per workload.
The laptop dynamically adjusts power even on AC. Ranges below are observed
minima and maxima. All results are local to these workloads and hardware.

**Finding.** The automatic choice approached resident decode speed but
missed a faster cold GPU configuration. The native Ollama comparison
cannot establish a matched win. On CPU, calibration frequently recovered
decode performance at substantial up-front cost. No measured wall-time
break-even was established.

## Why Vulkan won in 012

1. No directory or backend restriction. `execution.cpp` found both local
   packages. Vulkan had a matching Windows device, compute queue and storage
   features. A single NVIDIA adapter with system CUDA driver, LUID and PCI
   identity qualified for a provisional CUDA plan. Worker package integrity
   and PCI checks still precede use. Intel lacked a matching Vulkan proof
   and failed CUDA's vendor check. CPU exceeded available RAM. The approved
   8192/7000 MiB caps did not guarantee those amounts were free.
2. The planner swept reservations, layer splits and KV choices under live
   budgets. For Instant, 457 generated minus 349 rejected left 108, reduced
   to 21 after grouping. Quick had 457, 338, 119 and 24 respectively.
   Only representative rejections and the first eight candidates were
   logged. Exact reasons for each discarded split cannot be reconstructed.
   Both leading plans survived with 8 threads, 28 blocks plus output,
   device FP16 KV, 4096 context, 128/128, no flash. The seed and first
   competing backend were Vulkan and CUDA on the same adapter LUID. Interleaving
   exposes other backends before local refinements. CUDA flash ranked
   sixth counting from zero, beyond the Quick shortlist.
3. [Prediction](../optimizer.md) uses the same device capacity and host
   work for either API. Balanced cost 0.7 T + 0.3 F tied at 6.77196
   (Instant) and 6.91852 (Quick). The second sort key in `optimizer.cpp`
   sums host, local and non-local bytes. The b13361 backend reserves
   128 MiB more host memory for CUDA. In `placement.cpp` its shared
   allowance adds 64 MiB base plus 112 MiB aligned scratch/logits, and
   device buffers add 131 MiB for weight handling. **435 MiB more in
   total** at this shape. Matched manual validation confirmed the exact
   (host, local, shared) byte predictions of (1275416736, 5244809216,
   134217728) versus (1409634464, 5382172672, 318767104). The memory
   tie-break chose Vulkan. Neither backend had a measured speed advantage
   in this decision.
4. No compatible history was read. Earlier resident logs are outside
   DPAPI history and differ in prompt sequence, token count and lifecycle.
   Instant launched no trials. Quick admitted up to three near the seed.
   Trial 0 reached 55 °C but the enforced limit spanned 70.643–78.691 W.
   The ratio exceeds 1.05/0.95, so no single starting limit could pass
   both bounds. This is a **limit** range, distinct from power draw.
   Search stops immediately on an unacceptable sample, before CUDA.
   There were no groups of three for a median comparison. The result was
   a hardware estimate. No fallback occurred.
5. The earlier 49.95 tok/s used 255 decode intervals after two resident
   requests, KV cleared. The 33.03 tok/s used 31 intervals in a new worker.
   Its early/late windows ran at 24.06/50.76 tok/s. Lifecycle and prompt
   shape matter even when the throughput denominator excludes loading.
   The two historical figures cannot establish a backend speed ratio.

## Cold process comparison

42 Stories and 18 Qwen deliveries. Every delivery matched its workload's
raw output SHA-256, effective input count and requested length. No failures
or fallbacks. All searches used private per-round histories. Stories
generated and retained 6 short or 8 long candidates. Qwen generated 453
with GPU required (the CPU option in 012 was unnecessary). Live constraints
rejected 156–203 settings in automatic runs. Both GPU backends remained eligible.

Each row has three observations. Values are median [range]. R is percent
regret against the best complete manual median for that column. Negative
values mean a higher measured rate or lower elapsed time. Wall includes
launch, inspection, all search, final answer and exit. Net subtracts only
reported search. It can still benefit from warmer files or driver state.
First is the worker's time to first token from model load start. Rates
use output tokens minus one over decode seconds.

### Stories short · 10 in, 16 out

| Arm | Decode tok/s | R | Wall ms | R | Net ms | Search ms | Load / first ms | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual 4 | 3167 [2307–3282] | 0 | 135 [102–173] | 2.36 | 135 | 0 | 17/27 | 1166 |
| Manual 8 | 2433 [1174–2945] | 23.19 | 134 [130–136] | 1.64 | 134 | 0 | 17/28 | 998 |
| Manual 23 | 732 [679–928] | 76.88 | 132 [129–155] | 0 | 132 | 0 | 17/28 | 970 |
| Instant | 819 [726–949] | 74.13 | 136 [130–175] | 3.15 | 136 | 0.09 | 17/30 | 861 |
| Quick | 3632 [3539–3698] | −14.70 | 817 [756–836] | 517.70 | 111 | 687 | 17/25 | 1699 |
| Deep | 3751 [2600–3900] | −18.44 | 1206 [1157–1234] | 812.19 | 137 | 1069 | 17/27 | 1238 |
| Instant after Deep | 2907 [2301–3787] | 8.20 | 131 [128–134] | −0.55 | 128 | 3.26 | 17/25 | 1347 |

Quick cleared the throughput margin versus manual 4. Deep's range overlaps
it. No clear wall saving. Instant used 23 threads. Quick chose eight
(two unrestricted, one with affinity 21845). Deep and all history hits
used eight unrestricted. Quick sampled 3/6 candidates per round, Deep
5/6. Each history hit loaded 11 observations.

### Stories long · 67 in, 16 out

| Arm | Decode tok/s | R | Wall ms | R | Net ms | Search ms | Load / first ms | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual 4 | 3177 [3146–3211] | 17.69 | 133 [120–137] | 8.10 | 133 | 0 | 18/31 | 6257 |
| Manual 8 | 3860 [3792–3877] | 0 | 123 [110–136] | 0 | 123 | 0 | 17/29 | 6495 |
| Manual 23 | 653 [600–728] | 83.08 | 155 [138–161] | 25.85 | 155 | 0 | 17/33 | 5001 |
| Instant | 850 [764–2718] | 77.98 | 137 [133–166] | 11.31 | 137 | 0.08 | 19/32 | 5042 |
| Quick | 2798 [2331–2805] | 27.51 | 868 [644–868] | 603.99 | 134 | 725 | 17/30 | 5922 |
| Deep | 3683 [3535–3901] | 4.58 | 1509 [1488–1511] | 1124.64 | 134 | 1376 | 18/29 | 7295 |
| Instant after Deep | 3045 [1527–4040] | 21.11 | 141 [138–145] | 14.49 | 137 | 3.69 | 17/28 | 7481 |

Quick tested 3/8 candidates, kept 23 threads and selected 128/64 once.
One search stopped early for negligible improvement. Adding batch
variants for longer prompts can crowd thread alternatives out of Quick.
Deep tested 7/8 and all three chose eight threads, close to manual 8.
Each history hit loaded 13 observations and restored that setting.
The first three Quick candidates were all 23-thread settings (128/128,
64/64, 128/64). The eight-thread candidate at index 3 missed its cutoff.
Repeated deliveries with the same settings varied widely.

### Qwen short · 35 in, 32 out

| Arm | Decode tok/s | R | Wall ms | R | Net ms | Search ms | Load / first ms | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Manual CUDA | 48.54 [47.49–48.80] | 0 | 4280 [4263–7188] | 0 | 4280 | 0 | 1669/1849 | 209 |
| Manual Vulkan | 40.45 [35.07–40.76] | 16.67 | 5857 [5780–7331] | 36.86 | 5857 | 0 | 3650/4465 | 53 |
| Instant | 39.97 [28.38–41.95] | 17.65 | 7073 [5929–9227] | 65.28 | 7073 | 0.41 | 4626/5669 | 51 |
| Quick | 40.77 [40.73–41.34] | 16.02 | 15177 [14800–21192] | 254.64 | 5948 | 8899 | 3656/4519 | 52 |
| Deep | 40.98 [40.66–41.66] | 15.57 | 15089 [14903–20567] | 252.59 | 6192 | 9164 | 3862/4722 | 52 |
| Instant after Deep, miss | 40.21 [40.08–40.51] | 17.17 | 5847 [5816–6222] | 36.64 | 5847 | 0.58 | 3577/4411 | 53 |

All 12 automatic deliveries used the same eight-thread full Vulkan
configuration. CUDA was feasible and faster by the AC medians. Strict
70–80 W delivery counts were 3 CUDA, 2 Vulkan, 2 Instant, 1 Quick,
2 Deep and 2 misses. No complete strict comparison, so AC regret is
descriptive. Delivery limits spanned 59.71–80 W, peak draw 35.6–86.2 W,
peak temperatures 52–63 °C and initial RAM 4717–5161 MiB. Automatic
search tested only one or two of 37 retained choices per round.
Quick and Deep each reached CUDA once. All six searches ended on
conditions, accepting one Vulkan sample per mode in total. Deep left
one protected row in round three, insufficient for a measured selection.
No lookup reported reuse. No Qwen compatible-history estimate is available.

## Effort and cost recovery

| Workload | Quick trials / summed search s | Deep trials / summed search s | Quick / Deep decode break-even intervals |
|---|---:|---:|---:|
| Stories short | 21 / 2.060 | 33 / 3.197 | 728 / 1121 |
| Stories long | 19 / 1.981 | 39 / 4.121 | unclear / 1520 |
| Qwen | 4 / 32.996 | 4 / 32.229 | unclear / unclear |

Across the six Stories workload/round pairs, 11 of 12 searches reached a
measured decision, seven moderate and four low confidence. Search attempts
count private launches, including rejected measurements. Reference and
Instant runs launched zero. Delivery worker peaks across arms were
41.7 MiB working set and 53.7 MiB commit for Stories, 1180.2 and 5700.0
MiB for Qwen. Qwen peak local/shared GPU memory reached 4576/88 MiB.
All 112 Stories trials were accepted versus two of eight Qwen trials.
Summed search time including Instant and lookups was 11.380 s for Stories
and 65.229 s for Qwen. Stories initial free RAM was 4655–4787 MiB.
Sampled process-tree working sets reached 67.2 and 1216.1 MiB respectively.
The sampler can miss short peaks.

Divide incremental median search ms by the difference in median decode
ms per interval versus Instant. Require separated ranges. With actual
history reuse the short Stories rate would need about 1220 intervals
to recover the Deep seed, ignoring launch, lookup and prefill. Long
history rates overlap Instant. These are conditional projections over
repeated equivalent work. A 16-token reply has only 15 intervals, and
changing requested length invalidates history. No measured request-level
break-even for any mode. Qwen paid for trials without changing its choice.
A future test should compare a bounded preflight for unstable operating
conditions and remaining trial budget against immediate Instant. Preserve
the acceptance checks and evaluate on fresh prompts.

## Resident follow-up

All 30 sessions completed. One discarded warm-up request, then long
(1224 input tokens) and short (35), each with 96 outputs. The long
prompt is the first request of that shape. Miqos cleared KV. Direct
servers disabled prompt caching. Logs confirmed zero initial cached
tokens for both direct servers and controlled Ollama. For each task
only the first cache counter measures prior state. Later counters show
progress within prefill.

All controlled full placements confirmed 29 layers including output,
context 4096, 8 threads, batch/microbatch 128/128, device FP16 KV and
flash disabled except the named variations. Micro uses CUDA 128/64,
flash uses full CUDA, keys uses Vulkan Q8_0 keys and FP16 values, and
split uses a 5000 MiB cap with 26 blocks plus output and host KV on CUDA.
The first two rows in each table are manual test-worker replays.
Vulkan reproduces the automatic configuration. CUDA is the alternative.
They do not include optimizer time. Direct denotes llama-server b13361.

Values are medians with observed ranges. Worker times start inside
the worker. Server TTFT and total include loopback HTTP streaming.
Decode uses 95 intervals and each engine's decode clock. Compare
matching text groups and token counts only. A shared digest does not
establish correctness or task quality. No resident result enters regret.

### Qwen short

| Configuration | Decode tok/s [range] | First ms | Prefill tok/s | Total ms [range] |
|---|---:|---:|---:|---:|
| CUDA | 48.62 [46.92–48.70] | 36.6 | 992 | 1990 [1987–2063] |
| Vulkan | 50.65 [50.29–50.70] | 1034.2 | 34 | 2910 [2869–2915] |
| Micro | 48.76 [48.36–50.28] | 35.7 | 1016 | 1984 [1924–2000] |
| Flash | 51.68 [44.50–52.08] | 36.1 | 1003 | 1874 [1858–2176] |
| Keys | 32.52 [31.45–32.53] | 877.1 | 40 | 3798 [3795–3907] |
| Split | 33.56 [33.50–33.62] | 144.7 | 273 | 2976 [2957–2982] |
| Direct CUDA | 44.55 [42.99–48.17] | 81.5 | 1029 | 2197 [2054–2323] |
| Direct Vulkan | 49.60 [49.57–49.63] | 1109.7 | 33 | 3026 [3012–3040] |
| Controlled Ollama | 50.15 [45.26–50.28] | 84.3 | 1072 | 1973 [1964–2216] |

Three samples per arm with text digest prefix 584b0604.
The Vulkan replay approached controlled Ollama decode speed, yet took
about a second longer to start answering. Direct Vulkan showed a
similar delay. CUDA and controlled Ollama total ranges overlap.

### Qwen long

| Configuration | Text | Decode tok/s [range] | First ms | Prefill tok/s | Total ms [range] |
|---|---|---:|---:|---:|---:|
| CUDA | A | 42.95 [42.77–43.05] | 841.6 | 1457 | 3054 [3031–3065] |
| Vulkan | B | 46.76 [46.38–47.44] | 6815.5 | 180 | 8864 [8623–9148] |
| Micro | A | 44.10 [43.24–47.93] | 996.6 | 1230 | 3166 [2891–3194] |
| Flash | A | 45.35 [43.74–49.52] | 660.2 | 1858 | 2755 [2566–2888] |
| Keys | B | 27.76 [27.37–28.14] | 7958.8 | 154 | 11334 [11255–11384] |
| Split | B | 28.42 [27.82–28.44] | 3898.7 | 315 | 7258 [7240–7293] |
| Direct CUDA | A | 42.68 [42.38–43.69] | 1015.8 | 1229 | 3229 [3190–3287] |
| Direct Vulkan | B | 46.40 [46.19–46.51] | 6981.3 | 176 | 9029 [8821–9164] |
| Controlled Ollama | A | 36.67 [31.99–36.77] | 17904.6 | 69 | 20495 [20266–21750] |

Three samples each. Text A starts with SHA-256 3d00194a, B with 9d714fb8.
CUDA probe and direct CUDA times were consistently far below controlled
Ollama. Its own prompt evaluation accounted for almost all the gap.
This experiment cannot isolate the source of that first-shape delay.
Flash improved median long prefill here. Split saved GPU space at a substantial decode cost,
yet reduced total long latency versus full Vulkan in the same text group.
Quantized keys were slower on both prompts.

The original report at 8617b1a grouped the third Flash short output
separately (bba51b3f). All three token ID digests matched. The timing
marker preceded the last three bytes in one log. The b528b00 parser
includes bytes up to the final token report and verifies consistency.
Reanalysis changed the matching Flash group from n=2, 48.09 tok/s to
n=3, 51.68 tok/s. Timings and raw files are unchanged. Preserve both
`resident-report-before-tail-fix.json` and `resident-report.json`.

### Default Ollama and operating conditions

Ollama 0.40.21 defaults used CUDA, 29 layers, 4096 context, 16 threads,
512/512, FP16 and automatic flash confirmed enabled. Native templating
produced 1252 and 63 input tokens, with 23 prefix tokens reused on **all
six** measured requests. This violates the clean-cache criterion.
Native sampling also differed. No matched win over default is established.
For context only, long native decode was 50.81 [47.39–50.82] tok/s,
first 529 ms and total 2400 [2383–2609] ms. Short was 51.94
[45.46–52.07] tok/s, first 71 ms and total 1900 [1897–2177] ms.
Both native median totals were lower than the selected Vulkan replay.

Cold startup and peak memory were measured separately. For probes,
pre-load is entry to load call and includes hardware and worker setup.
Direct readiness includes loading. Direct load includes context from
server logs. Ollama readiness precedes the empty preload request.
Spawn includes the process harness. Values are median ms and maximum
sampled process-tree working set in MiB. They are not additive.

| Process | Spawn | Pre-load or ready | Load or preload | Tree MiB | Peak °C | Peak W |
|---|---:|---:|---:|---:|---:|---:|
| CUDA probe | 17 | 1476 | 2913 | 1107 | 67 | 68.5 |
| Vulkan probe | 17 | 384 | 4702 | 1127 | 72 | 83.1 |
| Direct CUDA | 8 | 3046 | 2595 | 1169 | 68 | 69.9 |
| Direct Vulkan | 32 | 6263 | 6006 | 1111 | 72 | 107.7 |
| Controlled Ollama | 6 | 8045 | 16379 | 1289 | 71 | 81.7 |
| Default Ollama | 7 | 5207 | 22498 | 1181 | 71 | 82.0 |

All sessions stayed on AC with 4408–6278 MiB initially available.
Worker NVML limits varied from 55 to 80 W. Server device samples at
250 ms reported power draw and temperature but power limit was unavailable.
Absolute server power readings are device-wide. Different limits, startup
paths and temperatures prevent a fixed-power ranking. Server processes
also lack the Miqos worker budget enforcement. All were private launches
with model release or process cleanup after the last request.

### Deferred 3500 MiB case

After all matrix jobs exited, idle headroom rose to 6030 MiB on AC.
Resumed the [012](012-optimizer.md) runner with the original protocol.
It skipped completed cases and checked 6045 MiB at dispatch against
5300 required. One CUDA-restricted Instant run used 23 threads, 14
blocks plus output, device KV on offloaded layers, FP16 and 128/128.
Predicted local plus shared was 3413.125 MiB. Peaks were 2606 + 146 =
2752 MiB, worker working set 3072 MiB. All 256 outputs completed after
46 inputs, 4096 context. Search 0.737 ms, first 2344 ms, prompt 80.94
tok/s, decode 12.354 tok/s, wall 25363 ms. No fallback. Limits 55–80 W,
peak 63 °C. This is one feasibility result, separate from 011's host-KV
placement and the independent matrix.

## Reproducing the run

Use the [012 Windows build and fixtures](012-optimizer.md), both complete
engine archives, the previously verified 6A Ollama model store and the
installed Ollama executable under LocalAppData. The machine had 24
physical cores. The harness uses this count to set core reservations.
Use an idle laptop on AC and a normal account for DPAPI. Keep the original
Release executables in `build/m6c1/Release`. CLI SHA-256 was
`477360d17632aadf5ced9db6fe80b8c7179e9ec39de3743521e40ee2fd5741cf`.
The test-only probe was built with the same sources. No reference
configuration reads a calibration directory.

```powershell
python -B benchmarks/test_validation.py
python -B benchmarks/validate.py cpu
python -B benchmarks/validate.py gpu
python -B benchmarks/regret.py
python -B benchmarks/validate_resident.py
python -B benchmarks/resident_report.py
```

The runners use the 6A process lock and a fixed `build/m6c2` root.
Run in a fresh checkout for an independent replication. Resuming checks
the saved protocol, row checksum and raw log digest. The per-session
records, individual server responses, logs, sampled process-tree memory
and GPU traces stay local. The analysis scripts read the records and
regenerate `cpu-report.json`, `gpu-report.json` and
`resident-report.json` with per-trial evidence and median/min/max
summaries. Reports are derived files. The scripts never feed them to
Miqos. Search evidence lives only in per-arm private subdirectories.

## Regression and next priorities

All seven offline harness tests passed. Using the 012 configuration
with a fresh `build/m6c2/regression` tree and both fixtures, Release
and Debug each passed 26/26 (10.47 s and 8.80 s). No compiler warnings
found. The build and CTest logs including separate LastTest copies are
in that directory. The capped artifact is `build/m6c1/qwen-final/cap.json`.

1. Test a backend-neutral comparison of cold loading, first-shape prefill
   and steady decode. Equal predictions plus a memory tie-break can hide
   large startup differences.
2. Before spending Quick's budget, check whether a comparison can finish
   under current power variation. Keep incompatible samples out of history.
   Include CPU thread diversity before filling the shortlist with batches.
3. Recheck first-shape latency and power with a different held-out workload
   and additional hardware. Keep cold and resident evaluation separate.
   Any algorithm informed by 013 needs independent new validation.
