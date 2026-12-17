# 013 · Independent optimizer validation

Frozen at df9d4c3 against d7cfd4f on the [012 laptop](012-optimizer.md).
See [matrix, eligibility and rules](013-plan.md). The optimizer, execution
policy and engine files were unchanged. Three seeded rounds per workload.
The laptop dynamically adjusts power even on AC. Ranges below are observed
minima and maxima, not population intervals. All results are local.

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
   competing backend were Vulkan and CUDA on LUID 78441. Interleaving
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
