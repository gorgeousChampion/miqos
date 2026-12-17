# Benchmark 010 — First use, residency and CUDA memory

## Scope

6B.1, 17 December 2026. Base `9fb7384`, server harness `8a179d5`, placement
and probe `e3f7532`. The live Qwen probe preceded the final mixed-pressure
diagnostic and optional fixture test. Executable hashes are in each
protocol. The [6A machine, packages and model SHA-256](009-competitive.md)
are unchanged. Windows 11 build 26300, i9-14900HX, RTX 4060 Laptop GPU,
driver 617.71, AC, observed maximum 69 °C. Miqos recorded 55–80 W enforced
limits. No clocks, power settings or user models were changed.

Read the existing 156 records. Run two fresh processes per server case,
in reverse order on the second pass. Run two separate Miqos probe processes
after interruption. Each process serves three greedy raw requests except
default Ollama. Inputs were the 6A short prompt, long prompt, then a short
variant starting with “Show”. All 30 requests generated 256 tokens.
The first request measures first use, with no discarded warm-up. The next
two use the same loaded model. OS and driver caches are uncontrolled.
Two observations describe these sessions only. Do not use them to rank engines.

All controlled sessions used 4096 context, 29/29 CUDA, 8 threads, batch
and microbatch 128, FP16 K/V on CUDA, and Flash Attention off except the
FA experiment. Miqos and direct used b13361 CUDA 12.4. Ollama 0.40.21
used its CUDA 13 runner and built-in warm-up. Log and API checks confirmed
placement, thread counts, context and cache. Controlled inputs were
46/1931/45 tokens with zero prefix reuse. Direct disabled reuse and Miqos
cleared KV before each subsequent prompt. Default Ollama used 16 threads,
512/512, automatic FA enabled and templated sampling. Its API reported
74/1959/73 tokens, including 23 cached prefix tokens on both later requests.
Default is an application reference only.

## Lifecycle and latency

Ranges in seconds across both processes. Init includes discovery through
Ollama API readiness. Direct init is readiness less logged load/context.
Miqos init covers program entry through the pre-load guard. Load includes
context for Miqos and direct. Ollama preload includes runner startup, weights,
context and internal warm-up. Its API did not separate weight I/O.
First-token time overlaps prefill and starts at the ready request boundary.
Miqos uses internal timings, the servers include loopback HTTP.
Cleanup includes worker teardown and exit or the server harness's unload
request (Ollama) and private process-tree stop. Harness is the measured
residual outside process timing. Setup verification and idle checks precede
the timer. Individual raw rows include request wall times.

| Case | Init | Load | First prefill | First token | First decode | Cleanup | Harness |
|---|---:|---:|---:|---:|---:|---:|---:|
| Controlled Ollama | 6.74–11.12 | 26.89–32.92 | 28.19–35.29 | 28.22–35.33 | 25.34–25.45 | .083–.114 | .057–.113 |
| Controlled + FA | 6.45–6.63 | 36.77–38.70 | 40.63–43.10 | 40.67–43.13 | 7.92–7.98 | .081–.115 | .056–.059 |
| Default Ollama | 7.68–11.44 | 39.33–45.42 | 23.28–24.22 | 23.31–24.24 | 6.53–6.58 | .077–.091 | .053–.060 |
| Direct CUDA | .62–1.47 | 3.03–3.05 | .39–.45 | .41–.46 | 5.31–5.35 | .163–.170 | .035–.040 |
| Miqos CUDA | 2.09–2.76 | 4.99–5.38 | .35–.44 | .35–.44 | 5.22–5.28 | .193–.235 | .013–.020 |

| Resident case | Long TTFT s | Long total s | Short TTFT ms | Short decode s | Short total s |
|---|---:|---:|---:|---:|---:|
| Controlled Ollama | 4.89–4.99 | 10.97–11.05 | 99–110 | 5.12–5.12 | 5.22–5.23 |
| Controlled + FA | 3.71–3.79 | 9.04–9.09 | 75–108 | 4.93–4.94 | 5.00–5.05 |
| Default Ollama | .87–.87 | 6.02–6.05 | 99–102 | 4.92–4.99 | 5.03–5.09 |
| Direct CUDA | 1.12–1.19 | 6.63–6.82 | 80–86 | 5.18–5.29 | 5.26–5.38 |
| Miqos CUDA | 1.06–1.17 | 6.34–6.59 | 35–36 | 5.10–5.10 | 5.13–5.14 |

Across the ten measured 6A controlled-full Ollama trials, the median
request minus engine time was 4.2 ms. Time to first token exceeded runner
prefill by only 35 ms median. Application time outside preload and request
was 9.57 s median. New process spawn calls took 3–14 ms for Ollama.
The large costs are API readiness, runner preload and first evaluation.
During the two controlled first-token waits, 223/243 NVIDIA clock samples
were below 500 MHz. This is consistent with waiting on host or driver work.
A loaded JIT library does not establish compilation as the cause.
Turning on FA alone shortened first decode substantially but increased
first prefill here. The original throughput regression largely disappeared
on the resident short prompt. The long request was also the first of its
shape. Differences in build, kernels and cache behavior remain.

Miqos DLL hashing took 1.06–1.41 s within 1.18–1.68 s of module setup.
Initial worker identity lookup took 531–552 ms, fresh recheck 28–32 ms,
parent startup/profile 163–164 ms, inspection 33–63 ms, planning under
1 ms, spawn 25–32 ms and backend init 113–253 ms. These are material
contributors to the earlier 1.30–2.07 s gap. The separate sessions and
different thread counts preclude exact attribution. Preserve integrity
checks. Test a cheaper identity lookup and measure verification separately
in 6B.2. No speedup claimed.

## Memory and failure analysis

All 12 historical failures, including warm-ups, had 3166 MiB local and
1454–1458 MiB non-local peaks versus predicted 3408 + 64 MiB. The sampled
peaks are separate maxima. The guard stopped loading after allocations
were visible. Sampling cannot enforce an instantaneous WDDM ceiling.
At 21 offloaded layers b13361 placed the output and 20 blocks on GPU.
Direct logs show 3082.33 MiB device and 1378.12 MiB CUDA_Host weights.
The remaining non-local usage includes runtime allocations. Direct host
KV was 224 MiB. Ollama partial split it into 160 GPU and 64 CPU.
See [decisions](../../DECISIONS.md) and [prediction rules](../recommendations.md).

With pageable CPU weights full Miqos logged a 292.36 MiB CPU weight buffer,
4168.09 MiB GPU weights, 224 MiB GPU KV, 67.25 MiB GPU compute, 9.50 MiB
host compute and 0.58 MiB host output. Predicted host/local/shared were
1344/5133/304 MiB. Observed worker peaks were approximately 1059 MiB
working set, 5727 MiB private commit, 4596 local and 88 shared. Commit
can include graphics backing. Keep its check separate from physical RAM.
Fragmentation and driver allocations are allowances, not isolated measurements.

The real Qwen directory with synthetic ample RAM and a 3500 MiB cap selects
15 blocks plus output, host KV, 3455 MiB host, 3126 MiB local and 304 MiB
shared. This needs at least 4783 MiB available RAM at the parent with the
1024 MiB margin. Two live attempts refused before loading. A nearby
snapshot showed only 3563 MiB available. The earlier diagnostic reported
only the last, GPU-limited placement. The new regression checks both limits.
Live partial Qwen remains open.

Separate Stories smoke runs used 128 context, 2048 MiB RAM and 16 output
tokens. 738 MiB GPU fit all blocks with host KV. 733 was refused.
735 loaded 3/6 blocks plus output (4/7), CPU weights 6.55 MiB, CUDA
weights 10.95 MiB, CPU KV 1.69 MiB, observed 108 local and 82 shared MiB.
This verifies partial execution on the fixture only.

## Local evidence

Under `build/m6b/`, keep `resident/` (eight server logs, telemetry,
session and request JSON), `audit.json`, `miqos-resident/trials/`,
`cap/trials/`, `stories-{733,735,738}.log`, and `verified-{Debug,Release}.log`.
Both configurations passed 24/24 including the optional Qwen planning
test and Python policy tests. To read all server results and historical
failures without starting an engine, run `python -B benchmarks/audit.py`.
The original `build/m6a/matrix/summary.json` SHA-256 still matches 009.
The adaptive screen has not run. See [handoff](../../HANDOFF.md).
