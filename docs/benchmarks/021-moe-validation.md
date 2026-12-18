# 021 — Independent heterogeneous MoE validation

**Recommendation for V1.** Retain explicit experimental consent and
Instant as the initial mode inside that opt-in. Keep automatic MoE
disabled by default and unavailable for strict quality requests. The
smoke sample supports a speed benefit under restricted GPU caps, but
every output violated the requested format. Even the fastest full-GPU
answers contradicted their own initial response.

## Independent smoke findings

Windows 11 build 26300, i9-14900HX, RTX 4060 Laptop 8 GiB, driver
617.71, AC, 18 December 2026. All 17 preselected cold jobs completed
under their caps. One observation per cell, no warm-up, fixed order,
no rejected rows or early EOG. GPU temperature samples peaked at 59 C.
The model occupies about 4 GiB. Restricting the GPU budget tests the
planner without establishing performance for a model larger than VRAM.

The smoke covers two fresh retrieval prompts, with the other four
workloads frozen for standalone execution. It provides no new scores
for arithmetic, instruction-only transformation, long generation or
conversation. No result below establishes a statistically stable
speedup, an independent engine comparison or broad model accuracy.

### Speed and resource use

G/N denotes GPU blocks and initial blocks with CPU experts, including
whole CPU blocks. Fixed arms use eight threads. Every automatic arm
selected 23 threads with device KV. The 2048 fixed expert arm used host
KV. Other fixed GPU arms put KV with their blocks. Threads, KV location
and the decode API therefore also vary between some comparisons.

First and end are cold milliseconds. Prompt and decode are tokens/s.
Memory columns are peak worker MiB. The first 14 rows use the same 35
prompt tokens and 24 output tokens. The last three have 69 and 32.

| Cap / arm | G/N | First | End | Prompt | Decode | WS | Commit | Local | Shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5632 direct full | 16/0 | 2922 | 3027 | 153.5 | 219.1 | 853 | 5089 | 4164 | 86 |
| CPU | 0/16 | 2203 | 2726 | 198.7 | 44.0 | 4128 | 4171 | 0 | 0 |
| 2048 conventional | 4/12 | 3825 | 4279 | 86.8 | 50.6 | 3791 | 5111 | 1242 | 98 |
| 2048 experts | 16/12 | 3411 | 3855 | 113.1 | 51.8 | 3483 | 4884 | 1338 | 96 |
| 2048 Instant | 16/13 | 3385 | 3764 | 87.1 | 60.6 | 3848 | 5121 | 1192 | 96 |
| 3500 conventional | 9/7 | 3081 | 3421 | 111.1 | 67.6 | 2577 | 5112 | 2458 | 98 |
| 3500 experts | 16/6 | 2591 | 2811 | 139.1 | 104.9 | 2261 | 5107 | 2770 | 96 |
| 3500 Instant | 16/6 | 2573 | 2797 | 138.5 | 102.6 | 2268 | 5120 | 2770 | 96 |
| 5632 conventional | 8/8 | 2689 | 3002 | 104.4 | 73.4 | 2838 | 5112 | 2196 | 98 |
| 5632 experts | 16/8 | 2754 | 3034 | 113.9 | 82.3 | 2727 | 5106 | 2304 | 96 |
| 5632 Instant | 16/0 | 2475 | 2580 | 174.3 | 218.5 | 854 | 5091 | 4164 | 86 |
| 3500 Quick | 16/6 | 2601 | 2840 | 124.6 | 96.4 | 2269 | 5120 | 2770 | 96 |
| 3500 Deep | 16/6 | 2598 | 2824 | 129.0 | 102.0 | 2269 | 5121 | 2770 | 96 |
| 3500 Instant lookup | 16/6 | 2609 | 2848 | 125.1 | 95.9 | 2269 | 5122 | 2770 | 96 |
| Positions full | 16/0 | 2438 | 2579 | 320.5 | 220.1 | 854 | 5090 | 4166 | 86 |
| Positions 2048 Instant | 16/13 | 3336 | 3813 | 136.6 | 65.1 | 3848 | 5120 | 1192 | 96 |
| Positions 3500 Instant | 16/6 | 3020 | 3347 | 189.7 | 95.0 | 2270 | 5121 | 2772 | 96 |

Instant decoded 19.7% and 51.8% faster than conventional partial
offload at 2048 and 3500. At 5632 it essentially tied direct full
GPU. Conventional offload never led decode here, though at 3500 it
used 312 MiB less dedicated GPU memory than Instant. At 5632 it also
had slightly lower cold latency than the fixed expert split. CPU
alone reached the first token fastest and completed this short request
sooner than either restricted Instant run. A generation objective need
not minimize time to an answer. Startup, warm file pages and changing
power headroom limit interpretation of single cold samples.

### Reliability

All 14 factual arms started with seven. Both full GPU runs on that
question later placed the same anchor in gallery four. All three
multi-position outputs included chalk, thread and wax in order, but
interleaved station names and unrelated words. The score is 9/9
requested material slots. **17/17 first-line content passes, 0/17
exact compliance passes, 0/17 repetition flags** describe only two
distinct inputs. The lexical screen misses contradictions, extraneous
continuations and some repetition. The first-answer failures of 020
did not recur on these inputs. The continued quality problems do not
support relaxing the gate.

Within each task prompt IDs matched. Direct replays on the eight
automatic jobs agreed on 208/208 forced choices with zero maximum
first-logit difference. Against the direct full GPU reference the
following differences remained. First differing output IDs use
zero-based positions.

| Task / Instant cap | Common top five | JS nats | Max logit error | First difference |
|---|---:|---:|---:|---:|
| Fact 2048 | 5 | .00571 | 1.15 | 4 |
| Fact 3500 | 5 | .00287 | 1.01 | 4 |
| Fact 5632 | 5 | 0 | 0 | none |
| Positions 2048 | 5 | .00149 | .69 | 31 |
| Positions 3500 | 5 | .00107 | .64 | 31 |

The largest factual divergence was .01208 nats and four common
top-five IDs for the 2048 fixed expert arm. Same-placement replay
supports adapter consistency. The difference between placements also
occurs with direct decoding. This implicates placement-dependent
backend arithmetic or routing, without separating the two. It does
not rule out defects shared by both paths. No router observation was
enabled during this evaluation.

### Forecast and selection

The 021 executable recomputes the unmodified heuristic for each actual
placement after selection. The CPU control forecast was 15.64 ms/token
versus 22.74 measured. Full offload was 7.20 versus 4.56. The CPU
estimate was optimistic and the full GPU estimate pessimistic. These
errors compound in ratios. Define speedup as CPU interval divided by
arm interval. Error is 100 times (forecast / observation minus one).

| Fact arm | Predicted speedup | Observed | Error | Semantic decode regret |
|---|---:|---:|---:|---:|
| 2048 Instant | 1.19 | 1.38 | -13.4% | 0.00% |
| 3500 Instant | 1.46 | 2.33 | -37.2% | 2.22% |
| 5632 Instant | 1.83 | 4.97 | -63.2% | 0.25% |
| 5632 direct | 2.17 | 4.98 | -56.4% | reference |
| 3500 Quick | 1.46 | 2.19 | -33.2% | 8.04% |
| 3500 Deep | 1.46 | 2.32 | -36.9% | 2.78% |
| 3500 lookup | 1.46 | 2.18 | -32.9% | 8.54% |

As in [020](020-moe-auto.md), speedup underestimation persisted, most
strongly when little work remained on CPU. The full direct planning
snapshot showed 80 W, compared with 55 W for full Instant. For the
same 740,665,344 logical active GPU bytes the forecasts differed
(7.20 and 8.54 ms) despite almost identical measured intervals
(4.56 and 4.58 ms). The forecast scales nominal device throughput
with the square root of the power limit. Snapshot and thread differences
are confounders. The byte model, bandwidth assumptions, CPU scaling
and dispatch costs are proxies. The prompt proxy also estimated 56
tokens where tokenization produced 35. No counters established
achieved bandwidth or physical transfer volume.

The fixed 2048 pair reversed its near-tie in predicted order. Instant
still beat both on decode. At 3500 the eight-thread expert arm narrowly
beat the same split with 23 threads. At 5632 the direct reference
narrowly won. These gaps are small compared with the observed spread
between identical 3500 choices. There is no evidence of a large
decode selection penalty within this candidate sample. A different
objective or an untested placement could change that conclusion.
Without any strict pass, strict regret is a quality failure throughout.
The positions subset lacks same-cap alternatives for regret.

### Calibration and stability

At 3500 all four modes selected G16/N6 with 23 threads, device KV and
the same output IDs. Decode ranged from 95.9 to 102.6 tokens/s. Both
restricted Instant choices were stable across the two prompts. This
is cross-task agreement, not repeat-trial stability. At ten total
requests, Quick and Deep projected comparison costs in the 8192 to
65536 ms band versus potential savings of 64 to 512 ms. They spent
about 1 ms on search and launched zero calibration trials. Completion
took 43 and 27 ms longer than Instant respectively. Those differences
cannot be attributed to calibration work. The subsequent Instant
lookup reused zero records. There is no measured benefit or demonstrated
payback here and no real-model warm-history comparison. The earlier
synthetic reuse check remains separate.

## Reproduction

Baseline cef7549, [protocol](021-plan.md) frozen at 26b32a8 and harness
at 4c639b7. Use the existing pinned engine directories and verified
OLMoE Q4_K_M from [019](019-moe-execution.md). Run from the repository
root in Windows PowerShell. Keep the original binaries when resuming a run.
Use a fresh label after any change to the model, executable, scripts,
hardware identity or assumed request count.

~~~powershell
$model = '.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
$limits = @{ Model=$model; RamMiB=7168; GpuMiB=5632; RestrictedMiB=2048 }
.\scripts\benchmark.ps1 -Suite moe-heldout -Run hold021 -Rounds 1 -Requests 10 @limits
.\scripts\benchmark.ps1 -Suite moe-heldout -Run hold021 -Summary
~~~

The first command continues the original one-round matrix on this machine
with matching binaries. Use a new label for a clean replication.
A round is 120 outer launches, six prompts with 20 arms each. Add
-MaxNew 1 to admit just one new outer launch. Repeat the same invocation
after Ctrl+C. Complete and failed rows, raw diagnostics and memory traces
remain in build/m6d2d/runs under the chosen label. Interruptions during
a worker retain a separate interruption record. Check the stop reason
before continuing. Summary reads local evidence without executing a model.

For three rounds on the same protocol, increase -Rounds to 3 under
the original label. For optional independent request-count sensitivity
use separate labels and the same limits.

~~~powershell
.\scripts\benchmark.ps1 -Suite moe-heldout -Run two021 -Rounds 1 -Requests 2 @limits
.\scripts\benchmark.ps1 -Suite moe-heldout -Run fifty021 -Rounds 1 -Requests 50 @limits
~~~

The summary groups observations by task, GPU cap and arm. Numeric arrays
are median, minimum and maximum. Memory values are bytes. Individual
comparisons include full-reference divergence, prediction errors,
quality failures and matched-length regret. A null regret has no eligible
comparison. Read raw answers as well as machine scores. The scripts
never install engines or acquire models.

## Measurement boundaries

The test-only moe_holdout target uses the stock optimizer, placement
verification, protected history, worker process and live resource guard.
Fixed arms call the pinned llama_decode entry point directly. Automatic
arms use the normal explicit llama_process batches. Measurements use
the same executable and library build. The direct controls share the
loader, kernels, memory checks and greedy decoder. They cannot isolate
a defect common to both paths or establish standalone llama-cli speed.

First-token and completion times start immediately before launching
the parent. Windows performance counters include startup, inspection,
search and loading through the first emitted piece or end of generation.
Worker prompt and decode rates exclude cold startup. Outer wall includes
cleanup and diagnostic output, plus direct replay on automatic arms.
Only generation completion is used for latency comparisons. Memory is
sampled worker high water, which can include diagnostic overhead and
miss short transients. Working set, private commit, dedicated and shared
GPU bytes are separate measures and must not be summed.

Model inputs are raw text. Generated response text is judged separately
from token divergence and exact compliance. First-logit Jensen-Shannon
divergence uses full softmax distributions. The automatic direct control
clears KV and feeds identical preceding IDs for each prediction after
the timed run. Neither the automatic search nor preset references receive
answers or scores. No optimizer coefficients changed.
