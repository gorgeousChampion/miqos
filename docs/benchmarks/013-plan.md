# Independent validation protocol · 6C.2

Frozen before collection against d7cfd4f. [Matrix and exact held-out text](../../benchmarks/validation_plan.py).
No tuning, optimizer changes, new models or downloads. Use the two SHA-256
fixtures and b13361 packages from 012 on this machine, AC, isolated sequential
launches, three rounds, seeded shuffle within rounds. Preserve all attempts.
Require idle engines and available MiB of 2048 for Stories, 3100 for full
Qwen, 3800 for split. Check 5300 before resuming only the deferred 3500
case from 012. The latter is a separate feasibility check.

## Primary comparison

Run the unchanged Release CLI from a fresh process each time. No discarded
warm-ups or cache flushing. For both Stories prompts use generation and
CPU only. For Qwen short use balanced with NVML, both backends eligible.
Use greedy raw input, no context reduction or advanced caches. Independently
run the fixed manual CLI settings (threads via core reservation, 128/128,
FP16, no flash, full GPU including output when requested). These alone
define the cold reference pool. Measure Instant with no history, Quick
and Deep each with empty private history per workload and round, then
Instant against that round's Deep directory. Randomize the Deep/history
pair as a unit. Classify misses separately. Only the optimizer may create
its own evidence. No reference data or previous pilot history is imported.

Require matching effective token counts, output text digest, expected
placement, limits and AC for primary comparisons. Use the first listed
manual case as output anchor. Show failures, missing data and fallback
explicitly. Report full AC laptop range separately from stricter GPU
comparisons (peak below 70 C, enforced limit stays within 70–80 W).
Flag missing readings and dynamic power. No fixed power assumption.

For each workload compare median delivery decode rate and median process
wall time including search against the fastest respective complete manual
median. Also show wall minus search and load, prefill and first-token
timings separately. Throughput regret = 100 (1 − selected/reference).
Latency regret = 100 (selected/reference − 1). Retain signs. These are
sampled references only. Report ranges, n, selection counts, trial effort,
resource peaks, errors and fallback. Call a difference clear only with
three matched samples per arm, separated ranges with a 5% gap and no
operating-condition mismatch. Other contrasts are exploratory.
For a reliable gain over Instant, divide incremental search ms by saved
ms per request excluding search or per decode interval (1000/rate).
Round up. Report no established recovery when the saving is unclear.
Warm reuse also owes the cost of seeding.

## Resident follow-up

Use separate test workers and isolated loopback servers. Run warm-up
then long and short Qwen requests, each with 96 outputs, context 4096,
eight threads. Check actual token counts, KV resets, runtime settings,
timings and GPU conditions. Direct b13361 CUDA/Vulkan and controlled
Ollama request greedy raw, 128 batch, all layers and FP16. Default Ollama
keeps native formatting and sampling with the same length request.
Compare delivered times, decode over 95 intervals and prefill separately.
Classify default, differing output, cache precision, placement, resource
enforcement, missing evidence and API timing boundaries separately.
Compare the manual replay of a matching automatic setting only as a
resident proxy. The shipping CLI exits after delivery. No server,
resident, partial or Q8 result enters cold regret. Vary microbatch,
flash, key precision and placement one at a time. No independent optimum
or statistical population claim.
