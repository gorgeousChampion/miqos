# 015 · Independent held-out optimizer validation

**Correct the optimizer further before 6D.** The revised
policy selected a competitive full-GPU configuration on the new prompts.
It missed the CPU targets often enough that a sub-3% claim is unsupported.
The short CPU case shows why calibration needs a repeatability check.
Identical settings in separate arms produced materially different medians.

## Scope and integrity

Frozen [protocol](015-plan.md) at 1888549 before collection. The
[plan](../../benchmarks/heldout_plan.py) pins the executable and fixture
digests, prompts, constraints and seed. The optimizer stayed at 93a8fca
(runtime b493a1b). The old comparison used the isolated 6C.1 Release
binary from 8b63937. Same Windows 11 x64 laptop, i9-14900HX (8P/16E),
15.73 GiB usable RAM, Intel UHD and RTX 4060 Laptop, NVIDIA 617.71, AC.
The local inventory contained Stories Q4_0 and Qwen2.5-Math-7B-Instruct
Q4_K_M. The large sparse GGUF is a test fixture. No downloads.

**Unseen prompts only.** No new model, quantization or hardware was tested.
The ledger asks the math model for a Python implementation of an arithmetic
audit. Identical output checks test comparability, not model quality or
correctness. These prompts were never used for 013 or 014. Each history
pair had a private directory, other arms had disjoint stores or disabled
history. No reference observations entered the optimizer.

Cold runs used fresh processes, no discarded warm-up and no file-cache
flush. Collection paused between 17 and 18 December 2026. The
first 12 full-GPU attempts preceded it. The prior optimizer's first Ask
launch stopped during Vulkan model loading at 3172 MiB available RAM.
The message could not distinguish a load error from allocation refusal.
The failure remains recorded. The remaining 36 GPU launches resumed after
verifying saved records and log digests. No completed trial was replayed.

## One-off selection and cold regret

Tale and Story are Stories continuations with 11/16 and 51/32 input/output
tokens. Ask is a 23/32 mathematical proof. Ledger is 1314/80. Each row
below has three matched deliveries. History rows include only confirmed
lookups after separate seeding. R is signed percentage regret against
the best complete frozen manual median **for that metric**. Rate uses
O−1 intervals. Wall includes startup, optimization, load, generation
and exit. Net subtracts search only. Worker uses worker first-token time
from load start plus decode time. Lower regret is better. Brackets
give full observed ranges, not confidence intervals.

| Case | Mode | Decode tok/s [range] | Rate R | Wall ms [range] | Wall R | Net R | Worker R |
|---|---|---:|---:|---:|---:|---:|---:|
| Tale | Instant | 1719 [1553–3118] | 36.97 | 215 [197–225] | 7.82 | 7.75 | 13.72 |
| Tale | Quick | 2007 [1816–3124] | 26.41 | 235 [214–241] | 17.72 | 17.59 | 12.81 |
| Tale | Deep | 2529 [2288–2674] | 7.31 | 204 [199–320] | 1.94 | 1.69 | 8.67 |
| Tale | History | 2635 [2467–3353] | 3.41 | 212 [192–231] | 6.06 | 2.19 | 0.36 |
| Story | Instant | 3312 [2658–3333] | 1.38 | 227 [226–231] | 0.28 | 0.21 | 3.55 |
| Story | Quick | 3099 [3086–3535] | 7.73 | 233 [218–258] | 2.97 | 2.85 | 3.10 |
| Story | Deep | 3058 [1921–3753] | 8.93 | 241 [228–249] | 6.75 | 6.63 | 22.88 |
| Story | History | 3194 [2370–3378] | 4.88 | 281 [242–282] | 24.08 | 18.08 | 17.13 |
| Ask | Instant | 45.36 [42.22–48.32] | 6.10 | 5242 [5218–7652] | 6.39 | 6.38 | 4.33 |
| Ask | Quick | 48.44 [44.90–49.04] | −0.28 | 4577 [4429–10624] | −7.09 | −7.11 | −23.95 |
| Ask | Deep | 47.38 [44.27–48.53] | 1.90 | 5151 [4653–6394] | 4.54 | 4.53 | 3.19 |
| Ledger | Instant | 44.74 [42.14–45.22] | 1.22 | 8159 [7084–9539] | 14.36 | 14.36 | 12.05 |
| Ledger | Quick | 44.30 [42.35–45.19] | 2.20 | 6668 [6618–11463] | −6.53 | −6.54 | −16.42 |
| Ledger | Deep | 45.20 [43.34–45.52] | 0.20 | 7171 [6475–8253] | 0.52 | 0.51 | −0.42 |

The fastest manual median decode rates were 2728 and 3358 tok/s on CPU8,
then 48.30 and 45.29 on CUDA8. Fastest manual walls were 200 ms (CPU4),
226 ms (CPU8), 4927 and 7134 ms (CUDA8). These are sampled references.
All three one-off modes chose CPU8 on both Stories cases and full CUDA23
on both Qwen cases, every round. No one-off launched trials. Thus the
CPU rates compare separate launches of the same winning thread count.
The high Tale regret is a measured target miss but does not establish
a 37% configuration penalty. On Qwen, fixed CUDA23 achieved 46.80 and
43.77 tok/s, within 3.2% and 3.4% of CUDA8 respectively. Overlapping
ranges preclude a reliable Quick advantage despite negative regrets.
Median Quick/Deep search took 0.25/0.51, 0.27/0.28, 0.67/0.53 and
0.81/0.56 ms respectively in table order. CPU23 gave only 1171 and
1123 tok/s. Vulkan8 gave 35.53 [32.88–41.48] on Ask and 43.59
[38.66–44.57] on Ledger. CUDA8 ranges were [42.31–48.84] and
[44.70–45.81]. Small gaps and overlapping ranges are inconclusive.

### Startup and previous optimizer

Medians. Worker first includes model load, context setup and prefill.
The residual between wall and worker also includes discovery, verification,
shutdown and process overhead. Do not add load to first again.

| Case | Instant load ms | Worker first ms | Prefill tok/s | Search ms | Old Instant tok/s | Old wall ms |
|---|---:|---:|---:|---:|---:|---:|
| Tale | 33 | 50 | 910 | 0.13 | 1459 | 213 |
| Story | 30 | 48 | 3605 | 0.15 | 1282 | 236 |
| Ask | 2860 | 3029 | 139 | 0.51 | 39.64 | 7052 |
| Ledger | 3421 | 4441 | 1360 | 0.50 | 45.19 | 8976 |

Old Instant used 23 CPU threads, Vulkan8 for Ask (only two successes)
and Vulkan4 for Ledger. Story decode improved with separated ranges.
Tale overlaps. Ask is incomplete. Ledger has similar rates and overlapping
wall times. No strict-power GPU comparison had three qualifying samples
for both the automatic arm and a manual reference on these two workloads.

## Measured amortization

Three blocks per strategy, 25 identical Tale requests each, one fresh
CLI launch per answer. Quick and Deep were each requested on the first
launch with horizon 25, then Instant against that block's private store.
All 225 launches chose CPU8, with zero trials and zero reuse. Four
additional checks at horizons 5 and 10 also skipped trials. The safe
one-request default is consistent with those outcomes.

| Initial mode | 1 request ms | 5 cumulative ms | 10 cumulative ms | 25 cumulative ms |
|---|---:|---:|---:|---:|
| Instant | 229 | 1029 | 2102 | 4701 [4092–5285] |
| Quick | 150 | 719 | 1470 | 3966 [3390–4994] |
| Deep | 145 | 908 | 1624 | 4490 [3483–5155] |

The ranges overlap. No calibration occurred in these blocks, so the
lower medians cannot be attributed to learning. **No measured break-even
was established.**

Separate Deep seeds at horizon 4096 launched 33 Tale and 36 Story trials
across three rounds each. Median search took 1.63 and 2.06 s.
All six Instant lookups reused 10–13 records
with no new trials. Tale kept eight threads. Story chose eight twice and
four once. Median lookup/search costs were 7.73 and 10.49 ms. Projecting
one seed plus 24 median hits gives 6941 versus 5386 ms on Tale and 9003
versus 5670 ms on Story against 25 independent Instant launches. Tale's
small median saving per hit is inside the noise. Story hits cost more.

Ask at horizon 100 launched two trials per seed and spent 16.05–25.14 s
searching. Two stopped for budget and one for operating conditions or
output. All three follow-up lookups missed. Median seed wall was 21.96 s.
Misses delivered 46.44 tok/s in 4554 ms median. They cannot qualify as
hits. No GPU history target or payback was demonstrated.

## Resource safety

All successful uncapped cold arms matched prompt counts, output text
digests and full output lengths. There were no delivery fallbacks.
Stories peaked at 41.5 MiB worker working set and 53.6 MiB private commit.
Qwen reached 1180.2 MiB working set, 5713.1 MiB private commit, 4592 MiB
local GPU and 88 MiB shared. Successful full-GPU trials began with
3379–5136 MiB available RAM. Enforced limits spanned 55–80 W, observed
peak draw reached 82.8 W, temperature peaked at 70 °C and reported
clocks spanned 210–2565 MHz. The 1 MiB CPU test rejected the request
before verification or loading as expected.

### 3500 MiB GPU cap

All 15 Ask trials passed the 5300 MiB screen with 5584–6160 MiB
available. The 8192 MiB RAM authorization and 4096 context stayed fixed.
All matched text and token counts, with 15 blocks plus output on CUDA
and FP16 KV on host. The sum of local and shared peaks was 2570 + 146
= 2716 MiB. Worker working set peaked at 2775 MiB and private commit
at 5438 MiB. Sampled process tree working set maxima for CPU, full GPU
and partial GPU were 66, 1232 and 2822 MiB respectively. Working set
and commit overlap. Never add them to estimate consumption.

| Mode | Decode tok/s [range] | Rate R | Wall ms [range] | Wall R | Net R | Worker R |
|---|---:|---:|---:|---:|---:|---:|
| Instant | 13.66 [13.52–14.62] | 13.09 | 7262 [7236–7278] | 11.67 | 11.66 | 21.32 |
| Quick | 14.19 [14.18–14.59] | 9.73 | 7275 [6277–7494] | 11.87 | 11.86 | 20.23 |
| Deep | 14.54 [14.19–14.74] | 7.46 | 7250 [7067–7307] | 11.47 | 11.46 | 20.92 |

All nine selections were CUDA23 without trials or fallbacks. Search
medians were 0.23, 0.30 and 0.26 ms. Instant load/first were 3129/3452 ms
with 91 prompt tok/s. CUDA8 had the best manual decode at 15.72
[14.79–15.79]. CUDA23 gave 14.26 [13.25–14.28] and the best manual
wall at 6504 ms. Decode gaps between CUDA8 and the automatic ranges
were below 5%. The rank suggests studying thread choice under split
placement, with insufficient separation to establish superiority.
Limits spanned 55–80 W, clocks 1890–2130 MHz and peak temperature
61 °C. One reading of 590.006 W in 2-cap-cuda8 is implausible.
Other runs peaked at 20.46–24.66 W. Each arm had only one sample
in the strict subset.

## Targets across workloads

Unweighted percentage medians and ranges. The wall column uses the same
workload coverage as throughput. Five workloads were scheduled for
each empty mode and three for history. No mode passed on every intended
case. Noise can change a pass count with only three samples per arm.

| Mode | Target | Passed / measured | Rate regret | Wall regret |
|---|---:|---:|---:|---:|
| Instant | ≤15% | 4/5 | 6.10 [1.22–36.97] | 7.82 [0.28–14.36] |
| Quick | ≤8% | 3/5 | 7.73 [−0.28–26.41] | 2.97 [−7.09–17.72] |
| Deep | ≤3% | 2/5 | 7.31 [0.20–8.93] | 4.55 [0.52–11.47] |
| Instant with hits | ≤3% | 0/2 | 4.14 [3.41–4.88] | 15.07 [6.06–24.08] |

The third history case had no hits. Overall cold accounting is 345
matched launches, one earlier optimizer failure and one expected refusal
across 347 attempts. The sampled best configurations give no global
optimality guarantee.

Across the nine one-off selections per workload, generated/retained
candidate counts were 6/6 for Tale, 8/8 for Story, 453/40–53 for Ask,
453/44–53 for Ledger and 226/10 under the cap. Changing live budgets
affected eligibility. The selected setting was stable within each
workload, even when measured rates were variable.

## Resident Qwen

Three randomized rounds per arm, one preload and one discarded warm-up,
then Ledger and Ask with 80 outputs each. The test probe replays fixed
configurations. CUDA23 reproduces the automatic choice. No production
resident mode or search was measured here. All probes, direct b13361
servers and controlled Ollama 0.40.21 confirmed full device placement,
4096 context, FP16 device KV, 128/128 batch, flash disabled, 1314/23
input tokens and matching raw greedy text without prefix reuse. For
3-cuda8 the warm-up's final eight bytes followed its timing marker.
Identical complete bytes and per-request token hashes across probes
and the independently streamed server text confirmed the split.

Medians with ranges for decode and total. TTFT and total use worker
timing for probes and streamed client timing for servers. Prefill and
decode use engine counters. All rates use tok/s and times use ms.
API overhead and buffering affect latency comparisons.

| Prompt | Arm | TTFT | Prefill | Decode [range] | Total [range] |
|---|---|---:|---:|---:|---:|
| Ledger | Miqos CUDA23 | 735 | 1792 | 46.40 [44.94–46.49] | 2434 [2431–2503] |
| Ledger | Miqos CUDA8 | 721 | 1826 | 46.54 [45.82–47.23] | 2418 [2376–2449] |
| Ledger | Miqos Vulkan8 | 863 | 1532 | 46.23 [44.65–48.93] | 2572 [2453–7687] |
| Ledger | Direct CUDA8 | 749 | 1820 | 47.09 [46.16–47.19] | 2427 [2414–2460] |
| Ledger | Direct Vulkan8 | 865 | 1564 | 45.04 [41.73–46.67] | 2759 [2603–7538] |
| Ledger | Controlled Ollama | 16864 | 78 | 35.22 [34.54–35.32] | 19138 [19102–19144] |
| Ledger | Default Ollama | 567 | — | 49.99 [49.96–50.18] | 2157 [2126–2159] |
| Ask | Miqos CUDA23 | 27.6 | 871 | 50.34 [50.21–50.36] | 1597 [1597–1601] |
| Ask | Miqos CUDA8 | 27.3 | 880 | 50.20 [50.15–50.35] | 1601 [1596–1603] |
| Ask | Miqos Vulkan8 | 41.8 | 627 | 50.36 [49.48–50.55] | 1611 [1605–1642] |
| Ask | Direct CUDA8 | 76.1 | 857 | 49.76 [49.24–50.00] | 1656 [1646–1685] |
| Ask | Direct Vulkan8 | 98.1 | 656 | 49.46 [48.89–50.03] | 1690 [1678–1714] |
| Ask | Controlled Ollama | 77.6 | 883 | 50.20 [50.19–50.31] | 1652 [1646–1678] |
| Ask | Default Ollama | 66.7 | — | 51.95 [51.95–52.04] | 1596 [1587–1604] |

**No demonstrated win over default Ollama.** Its native sampler and
template gave different answers, 1342/51 inputs and a 23-token cached
prefix. It used CUDA16, 512/512 and auto flash. Its Ledger was faster
descriptively. Ask walls overlapped. Native prefill is incomparable.

Against controlled Ollama, the eight-thread CUDA probe achieved about
32% higher Ledger decode and far shorter prefill. Controlled Ollama's
own prompt counters recorded 16.80–16.86 s. The cause is unresolved.
Ask decode was essentially tied. Direct CUDA and the probes had similar
decode rates and Ledger latency. Vulkan had large first-round Ledger
stalls in both implementations. There is no basis for a general
backend ranking. Cold Instant Ledger took 8159 ms versus 2434 ms for
the already loaded CUDA23 probe. Ask cold generated only 32 tokens,
so its total cannot be compared directly.

### Startup, footprint and cleanup

Startup medians use rounds two and three only to avoid round-one idle
holds. Spawn measures child creation. Load is engine load for probes,
load plus context from direct logs or the preload request for Ollama.
Ready includes initial setup and load. Session counts those once, then
warm-up and both responses. Probe session time sums the trace before
load and three worker durations including load in warm-up. Servers use
elapsed client time through the final response. Shutdown is excluded.
Times are ms. Peak WS is median sampled process tree peak over three
runs. Idle pairs are round-one tree working set / device-wide used MiB.

| Arm | Spawn | Load | Ready | Session [range] | Peak WS MiB | Loaded | Unloaded |
|---|---:|---:|---:|---:|---:|---:|---:|
| Miqos CUDA23 | 18 | 2060 | 3596 | 9476 [8899–10052] | 1093 | 1093 / 4591 | 39 / 0 |
| Miqos CUDA8 | 17 | 1963 | 3507 | 9307 [8980–9633] | 1090 | 1090 / 4591 | 39 / 0 |
| Miqos Vulkan8 | 20 | 3708 | 4508 | 11094 [10539–11648] | 764 | 759 / 4667 | 57 / 0 |
| Direct CUDA8 | 18 | 1905 | 2246 | 8295 [7826–8765] | 1156 | 1156 / 4595 | exit |
| Direct Vulkan8 | 7 | 4850 | 5139 | 11590 [11307–11874] | 989 | 857 / 4667 | exit |
| Controlled Ollama | 5 | 15656 | 19018 | 56406 [55117–57696] | 1478 | 1203 / 4599 | 70 / 0 |
| Default Ollama | 5 | 21936 | 25637 | 56114 [55050–57178] | 1169 | 900 / 4653 | 56 / 0 |

Probe idle before initialization was 14.2 MiB. Loaded memory includes
weights and runtime buffers. Device-wide zero at unloaded sampling
does not guarantee zero transient allocations. Earlier CUDA worker
counters still showed 104 MiB local and 76 MiB shared after freeing the
model. Ollama unload returned an empty model list within 124 ms.
All 21 private process trees exited. Direct servers had no separate
unloaded idle measurement.

Available RAM was 5674–6379 MiB. Probe limits spanned 55–80 W, clocks
210–2565 MHz, peak power 84.4 W and temperature at most 70 °C.
Server samples peaked at 70 °C and 2565 MHz. Power limits were
unavailable there. Some Ollama runs reported implausible 590.01 W
samples, retained like the cap anomaly. No power-efficiency inference
or complete matched strict-power resident comparison is possible.

## Engineering priorities

1. Establish stable short CPU measurements and quantify uncertainty
   with paired identical settings before changing ranking weights.
2. Check host thread diversity during split execution and track usable
   evidence per unit of calibration time under changing power limits.
   Diagnose GPU history misses without relaxing compatibility checks.
3. Investigate server prefill stalls and timing boundaries. Validate on
   new devices, weights and fresh prompts before making broader claims.
   Keep 015 out of training, tuning and future unseen validation.

## Reproduction and recovery

Use the [frozen protocol](015-plan.md) and pinned Windows environment.
Keep the 6C.1 CLI in `build/m6c1/Release`, the corrected CLI and probe
in `build/m6c3/Release`, the pinned engine directories, Stories fixture
and Ollama blob in the locations used by [the runner](../../benchmarks/heldout.py).
Use the original account for protected stores and GPU discovery. Start on
AC with other inference engines idle. Run sequentially from the repo root.
The first three commands skip completed records, including failures.
For analysis alone start at the fourth command.

```powershell
python -B benchmarks/heldout.py cpu series gpu
python -B benchmarks/heldout_resident.py
python -B benchmarks/heldout.py cap
python -B benchmarks/heldout_report.py
python -B benchmarks/heldout_sessions.py
python -B benchmarks/test_validation.py
python -B benchmarks/test_heldout.py
```

Local evidence stays in ignored `build/m6c4/{cpu,series,gpu,cap,resident}`.
The analysis scripts verify record checksums and log hashes and write
`cold-final.json` and `sessions-final.json`. These include all individual
timings, settings, regrets and excluded cases. Do not overwrite original
executables, trial files, sidecars or prior analysis when reproducing on
a different checkout. A new machine requires a separate protocol.

Regression used a fresh VS 2022 x64 tree at `build/m6c4/regression`
with b13361 enabled and both `MIQOS_STORIES` and `MIQOS_QWEN` set to
the pinned fixtures. Release and Debug each passed 26/26 CTest cases.
Both test logs and copies of LastTest.log are retained per configuration.
The two offline Python suites passed 7 and 5 checks respectively.
