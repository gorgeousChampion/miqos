# 025. Frozen readiness protocol, 22 December 2026

Freeze production at 4152b8e, b13361. No policy fitting, quality relaxation
or engine changes. Separate any safety fix and invalidate affected rows.
Use fresh x64 Release, this 24-core Windows laptop on AC and the existing
pinned local weights. Keep OS caches and power controls untouched. Serialize
launches, require fresh worker checks, no competitors running, RAM/GPU
ceilings 7168/5632 MiB. Stop on launch failure, pressure, loss of AC or
observed GPU temperature at least 80 C. No downloads or external servers.

## New evidence

* CPU smoke, Stories15M Q4_0, completion, context 128, 32 generated,
  1536 MiB RAM, no GPU. New prompt "The yellow kite landed beside a
  sleeping turtle. When the turtle woke up,". Three rounds, rotate the
  following groups left once per round. Fixed CPU4, CPU8, CPU23,
  Instant, Quick, Deep, then a separate forced Deep seed plus immediate
  Instant lookup in a fresh private store per round. Fixed counts via
  reserved cores on this host. Generation objective for automatic arms.
  Single-request economics except explicit seed. Quick 4 s, Deep and
  seed 5 s maximum search each. No warm-ups. No references in history.
* Standalone Qwen2.5-Math-7B-Instruct Q4_K_M math cases, context 4096,
  7168 MiB RAM, GPU required. Full allowance 5632, constrained 3500.
  Short prompt "Find the sum of the first 43 positive odd integers and
  justify the formula step by step." with 64 outputs at both caps.
  Long input prepends "A log entry contains no numbers. " 160 times,
  128 outputs at 5632. Fixed CUDA8, CUDA23 and Vulkan8 versus Instant,
  Quick and Deep, balanced, same rotation and timing limits, no seed.
  Three rounds per case. Require 5300 MiB available for restricted,
  3100 for full, 2048 for CPU. Split suites so a refusal stays visible.
  Through Codex limit Qwen to one short full round if safe.
* Fixed means manual backend and host thread budget, ordinary planner
  split under the cap. Record actual placement. Same raw prompt, greedy,
  F16, one sequence. Require successful delivery, same prompt token count,
  full output length and identical text digest against the first fixed
  reference, no fallback and peaks inside caps. Report mismatches
  separately. This tests equivalence only. No task accuracy inference.
  History requires an actual restore. Score only complete three-round
  arms against the best complete manual median for that metric.
  Rate regret = 100 (1 - median decode / best rate), wall regret =
  100 (median wall / fastest wall - 1). Preserve signed values and
  ranges. Targets 15/8/3/3 percent for Instant/Quick/Deep/hit. Treat
  overlapping ranges cautiously. Separate seed cost and avoided trials.
* One Release idle probe through passive, live and optional NVML.
  Add process I/O counters during settled windows. One fixed CPU Stories
  probe with two repeats in the same worker and idle holds before, during
  and after. Report load, context, first, prompt, subsequent decode,
  optimization and wall separately where available. Never score idle holds.
  Use [024](024-profiles.md) unchanged for CLI startup, hashing and
  Vulkan first use. No reboot or forced file cache eviction.

## Reuse and limits

Use [015](015-heldout.md) for three-round resident direct CUDA, Vulkan,
default and controlled Ollama under the original caps. These external
servers cannot enforce today's worker limits. No new unmanaged launches.
Keep [021](021-moe-validation.md) as the independent OLMoE Q4_K_M
quality and placement test and [022](022-memory.md) for transfer pairs.
Do not pool with new timings or describe older policy decisions as current.
Use 013/014 as development, 016–020 and 023/024 as diagnostics. Review
original evidence in place. Run Debug and Release regression, offline
runner checks and a clean committed-source build. Store new outputs in
build/m6f. Keep per-attempt logs, memory samples, checksums and protocol
bindings. Resume sealed trials without replay. Report pending cells.
