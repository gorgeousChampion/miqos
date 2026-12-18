# 021 — Independent MoE validation protocol

Freeze before inference against cef7549. The ordered [six raw workloads](../../benchmarks/heldout_moe.json)
give ID, maximum generated tokens, literal prompt and exact target where
applicable. No tuning, prompt editing, weighting changes or replacement of
unsuccessful cases after observing outputs. Keep 019/020 as development
evidence only. No change to shipping policy or to its constants.

## Arms and order

Use the approved 020 OLMoE Q4_K_M digest on AC, 512 context, greedy
decoding until EOG or cap, one sequence, F16 KV, Flash Attention off.
No warm-up. One isolated process per cold job. Retain engine verification,
tensor audit, private commit and live budget checks. Fixed arms use eight
threads, batch/microbatch 128/128 and the existing automatic static KV
placement. G excludes output and N includes all CPU blocks. Run b13361
llama_decode directly inside the guarded worker for fixed references.
Run the unchanged optimizer and llama_process path for automatic arms.
Allow automatic thread and cache placement decisions and record them.
Compare each automatic output against a separately cleared, same-settings
llama_decode teacher-forced replay after timing. Use identical prompt IDs
throughout each workload. This controls batch construction but shares
the model loader and backend kernels.

| GPU cap MiB | Conventional G/N | CPU expert G/N | Other fixed controls |
|---:|---|---|---|
| 5632 | 8/8 | 16/8 | Full 16/0 and CPU 0/16 with GPU disabled |
| 3500 | 9/7 | 16/6 | |
| 2048 | 4/12 | 16/12 | |

All jobs use a 7168 MiB RAM ceiling. Full GPU is a cross-cap quality
anchor only at lower budgets. Reuse the single CPU run per task and round
as a speed anchor across budgets. Automatic objective is generation.
Instant has no history. Quick and Deep each assume 10 identical requests
in total, with normal economics and separate fresh stores per round and
task. Follow Deep with Instant looking up that store. Count history as
reused only if records were accepted. No forced calibration. Optional
standalone sensitivity uses 2 or 50 requests in separate runs.

Each round starts with the short fact, full GPU and CPU, then fixed
pairs and Instant at 2048, 3500 and 5632. Next compare Quick, Deep and
history lookup at 3500. Then full GPU and both restricted Instant arms
for multi-position retrieval. These first 17 jobs are the maximum
development smoke. Finish remaining arms and workloads independently.
Reverse fixed pair order on even rounds. Keep dependencies in order.
One round is exploratory. Use at least three for variability. Failures
remain recorded. Stop on failure, lost AC or sampled GPU temperature
at or above 80 C. Resume only identical protocols with checked hashes.

## Frozen scoring

Trim outer whitespace. For the first four tasks compare the first
nonempty line. Fact accepts the first word seven or digit 7, positions
require the three material names in order (also score each slot), format
requires the first word lantern, and math requires first integer 15.
Ignore case for content. Exact compliance requires the entire trimmed
response to equal the target, case and punctuation included.
For long generation require lighthouse, lamp, radio and storm as words
and separately at least three sentence endings. For chat require Friday
and noon or 12 pm, and separately one complete sentence. Count a sentence
ending as a run of .!? followed by whitespace or end. These are lexical
proxies. Inspect examples for meaning. Flag empty text or any word
four-gram appearing at least three times as degeneration. Report early
stops, content, compliance and degeneration separately.

Measure top-five set intersection, maximum absolute first-logit error,
full-softmax Jensen-Shannon divergence in nats and first differing
greedy ID versus full. Direct agreement requires zero first-logit
error and zero greedy disagreements on forced output prefixes. Record
mismatches, never discard them. A semantic pass requires content,
no degeneration and direct agreement if automatic. Strict pass adds
compliance. For each gate report generation regret 100(1 - selected
rate / best passing rate) within task, round, GPU cap and equal output
length over fixed arms plus cold Instant. Include a faster passing
challenger in its own denominator. An ineligible choice is a quality
failure, never zero regret. Missing comparators are unknown. Also report
raw rank independent of quality. Avoid claims of global optimality.

Collect worker prompt and generation rates, first-token time, elapsed
request through generation including search, outer wall through diagnostics,
working set, private commit, local/shared GPU peaks, optimizer time, trial
count and history reuse. Compare estimated CPU-to-selected interval ratio
from candidate details against selected/CPU measured decode rate, with
relative error 100(predicted/observed - 1). Compare available alternative
rankings with measured order. Report selection frequencies, median and
range per matched arm, and incremental Quick/Deep costs against Instant.
No stable advantage from a single sample. No recommendation to promote
without repeated independent quality and resource evidence.
