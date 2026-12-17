# 015 · Frozen independent protocol

Test 93a8fca (runtime b493a1b) without changes. The [machine-readable
plan](../../benchmarks/heldout_plan.py) fixes both fixture SHA-256 values,
executable hashes, held-out text, context, output lengths, objectives,
caps, arms and seed. Use the 013 laptop on AC with installed b13361 and
Ollama 0.40.21. Local inventory found no third real model in build or
the Ollama store. Evaluate prompt transfer only. Qwen is approved for
math, so the ledger is arithmetic with a Python implementation requested
under the math policy. No code-specialist capability or answer quality
claim. Never import these results into development or user history.

## Cold arms

Three randomized rounds within each fixture, seed 6415. One fresh
process per delivery, no discarded warm-up or cache flush. Greedy raw,
single sequence, no advanced techniques. Fixed manual CLI arms named
by backend and threads, FP16 KV, 128/128, no flash. Require full GPU
including output with NVML on ask and ledger. Require partial CUDA with
the planner's feasible KV choice on cap. Compare Instant without history,
Quick and Deep with empty private stores and one-request horizons,
plus the isolated 6C.1 Release Instant on uncapped cases. Quick/Deep
budgets 6/10 seconds CPU or 22/45 GPU. No shipping score changes.

Randomize a separate Deep seed and Instant history pair as one block in
each CPU round, horizon 4096 to exercise admission. On ask attempt the
pair with horizon 100 each round. Classify zero reuse as a miss. Every
pair, arm, workload and round owns its own private history. No cross-arm
priming. Exclude seeding from history-hit latency and report it separately.
Do not assume a seeded comparison is conclusive.

Require idle engines, AC and available RAM at dispatch of at least 2048
MiB CPU, 3100 full GPU or 5300 capped. Defer below the screen, including
on resume. Attempt one 1 MiB RAM CPU request expecting refusal before
generation. Check actual backend, threads, placement, prompt count, full
output length, cache, caps, AC, fallback and text digest against first
listed manual arm. Preserve and separate differing output and failed
attempts. No retries to improve scores. Peak temperature must be below
80 °C on GPU. Report the natural AC power range and a sensitivity subset
where limits stay 70–80 W and peak is below 70 °C. Exclude missing readings
from that subset. No controlled-power or cross-machine inference.

Use three valid samples per arm and reference, median and range. For
each workload compare against the fastest complete matching manual
median for each metric. Report signed percentages 100 (1 − selected /
reference) for decode throughput over O−1 intervals and 100 (selected /
reference − 1) for minimized times. Report process wall including search,
wall less search, and load-to-last-token proxy (worker first + decode).
Report stage timings, selected settings and resource peaks separately.
Aggregate unweighted workload regrets by mode with median, range, pass
count and coverage. Apply targets to each complete median. Overall
success requires every intended workload to meet target. Missing evidence
cannot count as a pass. Treat range overlap or gaps below 5% as inconclusive
for superiority. The frozen pool gives an empirical reference only.

## Cost recovery and servers

Measure three randomized blocks of 25 identical tale deliveries per
strategy. Instant alone versus Quick or Deep with horizon 25 followed by
Instant using only the strategy's own history. Report actual cumulative
walls at 1, 5, 10 and 25, including all launches. Also exercise horizons
5 and 10 once each with fresh stores. For high-horizon CPU pairs project
seed wall + (n−1) times the hit wall against Instant. Report a reliable
break-even only for sustained separated savings across all rounds.
Keep projections separate from actual sessions.

Three randomized resident rounds per arm, each with fresh preload, one
warm-up prompt, ledger then ask, 80 outputs each. Test-only Miqos
probes replay fixed settings, no shipping resident mode. Clear KV,
disable direct prompt caching and verify server counters. Controlled
Ollama and direct b13361 use 8 threads, 4096 context, full GPU, 128 batch,
FP16, no flash, raw greedy, repeat penalty 1 and seed 42. Isolate native
Ollama with length only. Separate divergent text, formatting, sampling,
prefix reuse, missing evidence and API timing boundaries. Measure spawn,
load, TTFT, prefill, decode and total separately. Sample loaded and
unloaded idle memory in round one where supported, check private server
cleanup and count startup only once per session. No server or old
optimizer timing enters manual regret. Use the existing 6A lock and
persist trial records as they complete.
