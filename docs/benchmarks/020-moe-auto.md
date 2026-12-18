# 020 — Automatic MoE placement and numerical controls

18 December 2026. **Opt-in only.** Direct b13361 decoding reproduced
Miqos at each tested placement. Different placements changed answers.
Both restricted Instant choices missed the locker question. Leave
quality-sensitive and default automatic MoE execution disabled.

## Protocol and evidence

Release on Windows 11 build 26300, i9-14900HX, 16 GiB installed,
RTX 4060 Laptop 8 GiB, driver 617.71, AC. Only the [019 OLMoE
Q4_K_M file](019-moe-execution.md) was used for live model tests.
SHA-256 matched 3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe.
The RAM ceiling was 7168 MiB. GPU caps include dedicated and shared use.
All observations are one cold worker per case without warm-up. Filesystem
and driver caches may have been warm. No confidence interval is justified.

* The probe at f44262c produced 11 sealed controls in
  build/m6d2c/runs/control020/moe-parity. The initial instrumented
  experiment is separate in check020. All seven comparable 019 records
  passed integrity checks and reproduced their original prompt token
  hash, generated IDs hash and suffix perplexity.
* The Release CLI at c8e465f produced three Instant observations in
  build/m6d2c/runs/instant020/moe-auto. A one-trial run resumed for
  two more without repeating the completed row. Each directory retains
  its original executable(s) beside the suite. Later changes in a1b0019
  tightened fallback, calibration and reporting. No repeat of valid
  measurements. The final reader verified all 14 sealed records.
* Same raw prompts, no chat template, one sequence, context 512,
  F16 keys and values, Flash Attention off, batch and microbatch 128,
  greedy argmax, stop at EOG or 24 generated tokens. All controls
  reached 24. Within each task the literal token IDs and their SHA-256
  matched. The locker prompt had 36 tokens and the capital prompt 30.
  Automatic runs used the same locker text and tokenizer, reported
  36 inputs and 24 outputs. Only the test probe exports token IDs.
* The worker verifies tensor buffer placement before output. Each
  control used eight threads. After generation it cleared KV and
  called llama_decode directly with implicit positions on the same
  verified model and context. It fed the actual preceding IDs and
  compared every greedy choice with the explicit llama_process path.
  This controls for adapter batch construction. Both paths share the
  same library, kernels, tokenizer and loader. No independent engine
  or separately loaded llama-cli was tested.
* First-step logit maximum absolute error was **zero** for all 11
  direct replays and **264/264** greedy choices agreed. A separate
  teacher-forced pass scored the same last 16 prompt tokens across
  placements, using exp(mean negative log probability). These short
  suffixes cannot estimate general corpus perplexity.

## Numerical results

G excludes the output layer. N includes whole CPU blocks and any
extra blocks with CPU routed experts. Comparisons use each prompt's
full GPU reference. JS is Jensen-Shannon divergence in nats over the
complete first softmax. Top 5 counts common IDs. Delta is the maximum
absolute first-logit difference. First difference is zero-based across
free-running tokens. Route overlap is the mean fraction of common
top-eight expert IDs in the separate diagnostic pass.

| Task / placement | G/N | First answer | First difference | Delta | Top 5 | JS | Suffix PPL | Route overlap |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Locker full | 16/0 | 3719 | reference | 0 | 5 | 0 | 19.86 | 100% |
| Prefix | 16/8 | 8 | 0 | 1.186 | 4 | .0192 | 20.48 | 99.03% |
| Conventional | 8/8 | 3 | 0 | 1.838 | 4 | .0548 | 21.33 | 97.94% |
| All CPU experts | 16/16 | 8 | 0 | 1.155 | 4 | .0160 | 20.93 | 98.96% |
| CPU | 0/16 | 3 | 0 | 1.652 | 4 | .0465 | 21.54 | 97.71% |
| 3500 conventional | 9/7 | 3 | 0 | 1.869 | 4 | .0490 | 20.51 | 97.99% |
| 3500 experts | 16/6 | 8 | 0 | 1.292 | 5 | .0316 | 20.69 | 98.98% |
| 2048 conventional | 4/12 | 3719 | none | 1.689 | 4 | .0446 | 21.29 | 97.74% |
| 2048 experts | 16/12 | 3719 | none | .715 | 5 | .0095 | 20.46 | 98.61% |
| Capital full | 16/0 | Rome | reference | 0 | 5 | 0 | 12.67 | 100% |
| Capital prefix | 16/8 | Rome | none | 1.123 | 5 | .0104 | 12.92 | 99.00% |

The earlier retrieval criterion accepted a correct first number even
when the model echoed the question. **Zero of 11** obeyed the strict
answer-only format. The raw completion prompt and model's instruction
following limit the task. Sampling randomness and an ignored placement
do not explain these observations. The first two logits differed by
0.809 on the full locker arm and only 0.018 on the prefix arm, where
the winner changed. The capital prompt had margins of 4.171 and 2.764.
Different CPU and GPU arithmetic, kernel choice and route changes are
plausible contributors. A backend defect has neither been demonstrated
nor ruled out. There is no evidence for a universal safe split.

The first full-GPU experiment requested routing while measuring direct
logits. This changed logits by up to 0.712 without changing greedy IDs.
Moving route inspection to a separate cleared prefill removed the
direct error. Graph observation can perturb execution. On the locker
prompt the probe saw 36 rows for each of 15 blocks and one last-block
row. For G16/N8, 41 of these 541 sets changed against full, beginning
at block index 2. These are instrumented routes only. The 2048 expert
arm also used host KV, so that comparison cannot isolate the FFN split.

## Performance and memory

Times below are worker load-to-first in milliseconds, prompt and
generation throughput in tokens/s. Memory fields are observed worker
peaks in MiB. Working set includes resident file-backed pages and is
distinct from private commit. WDDM shared usage can draw on host RAM.
Do not sum these columns. Sampling can miss transient peaks.

| GPU cap / arm | G/N | First ms | Prompt | Decode | WS | Commit | Dedicated | Shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5632 full | 16/0 | 1279 | 149.5 | 217.6 | 869 | 5104 | 4166 | 86 |
| 5632 prefix | 16/8 | 2255 | 119.5 | 87.5 | 2741 | 5119 | 2306 | 96 |
| 5632 conventional | 8/8 | 3087 | 97.8 | 63.6 | 2854 | 5126 | 2198 | 98 |
| 5632 all CPU experts | 16/16 | 2788 | 87.7 | 45.4 | 4598 | 5115 | 444 | 96 |
| CPU | 0/16 | 2391 | 190.6 | 42.2 | 4128 | 4171 | 0 | 0 |
| 3500 conventional | 9/7 | 1574 | 114.4 | 81.2 | 2590 | 5125 | 2460 | 98 |
| 3500 experts | 16/6 | 2588 | 119.6 | 105.0 | 2277 | 5122 | 2772 | 96 |
| 2048 conventional | 4/12 | 2870 | 91.9 | 51.9 | 3807 | 5124 | 1244 | 98 |
| 2048 experts | 16/12 | 2788 | 122.2 | 49.2 | 3499 | 4899 | 1338 | 96 |
| 5632 Instant | 16/0 | 1279 | 149.1 | 219.9 | 854 | 5089 | 4164 | 86 |
| 3500 Instant | 16/6 | 1595 | 117.0 | 101.5 | 2267 | 5119 | 2770 | 96 |
| 2048 Instant | 16/13 | 2518 | 90.1 | 65.2 | 3847 | 5119 | 1192 | 96 |

Instant optimized generation, with no history. It selected 23 threads
and device KV in all three cases. The 2048 choice traded an extra CPU
expert block for device KV and answered 8. The 3500 choice also answered
8. Only 5632 retrieved 3719. The 2048 conventional control was slower
but retrieved the number. These are distinct thread and placement
choices, not matched speedup measurements. During automatic generation,
sampled steady WS / commit / dedicated / shared MiB were respectively
853 / 5089 / 4163 / 86, 2267 / 5118 / 2770 / 96 and
3847 / 5119 / 1192 / 96 from highest to lowest cap.

The [ranking model](../moe.md#automatic-static-search) considered 906
settings per request, rejected 0, 120 and 420 on hard constraints,
and retained 82, 66 and 66. Search took 0.81 to 1.01 ms excluding
profiling, file inspection and execution. Relative to eight-thread CPU,
estimated decode speed ratios were 2.17, 1.62 and 1.19. Observed ratios
using the separate CPU control were 5.21, 2.40 and 1.55. Relative errors
(predicted / observed minus one) were about -58%, -33% and -23%.
The estimate ranked the GPU choices ahead of CPU but underestimated
their benefit. Probe and CLI builds differ. No measured link bandwidth,
synchronization cost, expert cache hit rate or paging rate is implied.
These restricted budgets do not demonstrate a model larger than VRAM.

## Regression and independent runs

Debug and Release each passed 43/43. Synthetic tests exercise automatic
CPU execution for four architectures, invalid metadata, resource pressure,
consent, strict quality, fallback evidence, numerical comparisons, stopping,
resume and tamper detection. The tiny OLMoE fixture produced no visible
text and two unranked timing samples. A sandboxed calibration could not
save protected records and stopped collecting. In ordinary Windows
execution the tiny synthetic Qwen3 MoE Deep run saved 12 records across
six candidates. Instant accepted 12 and ran zero calibration trials.
This tests history mechanics only. Real Quick and Deep benefits remain
unmeasured.

Run from the repository root in Windows PowerShell with the existing
Release build and approved local GGUF. These are **new** independent
runs. Each round has 27 launches per suite before any internal calibration.
Use -MaxNew 1 for a single new outer job. Repeat the identical command
to resume. Ctrl+C interrupts, completed and failed rows are retained.
Use a new label if binaries, runner, hardware, protocol or model change.
Summary reads sealed records without launching inference.

~~~powershell
$model = '.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
$limits = @{ Model=$model; RamMiB=7168; GpuMiB=5632; RestrictedMiB=2048 }
.\scripts\benchmark.ps1 -Suite moe-parity -Run parity020 -Rounds 1 @limits
.\scripts\benchmark.ps1 -Suite moe-auto -Run auto020 -Rounds 1 @limits
.\scripts\benchmark.ps1 -Suite moe-parity -Run parity020 -Summary
.\scripts\benchmark.ps1 -Suite moe-auto -Run auto020 -Summary
~~~

Automatic jobs cover Instant, Quick and Deep. Default one-request
economics disable history and avoid paid calibration. For a separate
hypothetical repeated workload, use the following with a short run label.
Quick and Deep use their own protected stores inside that run. The cost
gate may still skip trials. Instant remains a cold estimate.

~~~powershell
.\scripts\benchmark.ps1 -Suite moe-auto -Run reuse020 -Rounds 2 -Requests 10000 @limits
~~~

The suites bind the script, executables, model digest, host and settings.
The original smoke directories are evidence snapshots. Their manifests
predate subsequent changes and must not be reused for new launches.
