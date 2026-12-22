# 024. Persistent profiles, startup and first use

## Protocol and scope

Windows 11 build 26300, Core i9-14900HX, 16 GB RAM, RTX 4060 Laptop
8 GB, AC power. Compare the retained 6D.4 Release CLI from the
[f946a4c baseline](023-backends.md) with 6E Release through 04c9fc5.
The isolated telemetry probe was measured during 9ac32f5. Runner
8836f50 records executable and script hashes in the protocol. Use the
existing b13361 engine, Stories15M Q4_0 and the local Qwen2.5-Math-7B-Instruct
Q4_K_M blob. No cache flush, forced power state, downloads or tuning of
system settings. This is a bounded, single-machine diagnostic.

From the repository root in a regular PowerShell session with the
existing build/m6d4 and build/m6e Release binaries and approved files,
use a fresh label. The first command limits new launches. The second
resumes the same protocol, including after interruption. The third only
checks saved evidence. The last command measures idle phases separately.

```powershell
.\scripts\benchmark.ps1 -Suite profiles -Run independent024 -MaxNew 3
.\scripts\benchmark.ps1 -Suite profiles -Run independent024
.\scripts\benchmark.ps1 -Suite profiles -Run independent024 -Summary
.\build\m6e\Release\idle_benchmark.exe
```

The pilot used label `pilot024`. All 15 launches exited successfully.
Summary verified retained records, logs and memory sidecars under
`build/m6e/runs/pilot024`. The profile store is private to that run.
Keep original binaries for resume. A failed launch remains evidence.
Do not use this protocol as a controlled comparison of storage devices
or a competitive ranking.

## Startup and discovery

Each CLI invocation starts a new process. Wall time includes launch,
reporting and exit. No discarded warm-ups. Three passive launches per
binary followed by one Windows live and one optional vendor launch.
Baseline ran first. The new passive and vendor commands included timing
diagnostics. First observed runs are cold processes with unknown OS cache
and GPU state. Repeats can benefit from warm files and driver state.

| Time in ms | 6D.4 | 6E |
|---|---:|---:|
| First observed passive launch | 85.75 | 28.96 |
| Two passive repeats | 24.22, 23.72 | 28.55, 25.11 |
| Optional Windows live launch | 1656.73 | 79.91 |
| Optional NVML launch after live | 54.62 | 72.58 |

6E internal passive profiling took 9.95, 9.46 and 9.77 ms. Timing
inside the old CLI was unavailable for this series. The earlier
`helper-info.log` recorded 1644.81 ms in Windows discovery and 1714.73 ms
including optional telemetry. A later idle probe measured 14.00 ms
passive, 478.31 ms live and 505.74 ms including vendor data. Windows
live discovery can still exceed the one-second profiling goal. Ordering
and possible GPU wake-up confound the live comparison. Passive launch
met the two-second target. Normal startup does no profile scan, model
hashing, engine initialization or vendor polling.

## Persistent versus temporary memory

The idle probe settled for one second per phase and sampled 20 times
at 200 ms intervals. Median process working sets from [023](023-backends.md)
and `build/m6e/helper-idle.log` follow.

| After phase | 6D.4 MiB | 6E MiB | 6E private commit MiB |
|---|---:|---:|---:|
| Passive | 9.61 | 9.68 | 1.81 |
| Live Windows | 9.61 | 9.68 | 1.78 |
| Optional NVML, helper exited | 31.21 | 9.95 | 1.86 |

After discovery, idle process CPU rounded to 0.0000% in both probes.
The new idle entry phase measured 0.0119%. These short windows meet
the 0.5% target at probe resolution. No vendor helper remains alive.
The retained NVML path saved about 21.26 MiB. During that call the
child peaked at 28.23 MiB and the sampled parent plus child reached
38.18 MiB. The sum can count shared pages twice and miss short peaks
between 5 ms samples. Helper elapsed time was 46.18 ms, including
25.13 ms inside vendor collection. In the pilot these were 38.61 and
17.96 ms. The difference includes process setup, communication and
cleanup. Optional telemetry costs extra time and can wake the GPU.
Clock and memory readings were returned for the matched NVIDIA adapter.
Independent sensor accuracy was not measured.

Windows reported 0 MiB local and non-local usage for the reporting
process in both the baseline live snapshot and the post-exit check.
NVIDIA adapter-wide committed/resident readings were 4/4 MiB in both.
These snapshots cannot attribute transient driver allocations or prove
zero usage for exited workers. Idle network and disk activity, long
duration CPU behavior and a combined GUI footprint remain unmeasured.

## Lookup versus verification

[016](016-reliability.md) measured 2476.58 ms for one partial Qwen
history lookup and 3.54 ms for eleven CPU observations. The old totals
did not isolate hashing. Here one Stories CPU Deep run used 1536 MiB
authorized RAM, context 128, 16 reply tokens, completion prompt
`Once upon a time` and a five-second calibration limit. It recorded
13 accepted observations across a seven-candidate search in 1335.16 ms
(1452.00 ms process wall). A separate Instant process restored all 13,
ran zero new trials and spent 5.66 ms in optimization (131.41 ms wall).
Eight CPU threads, copy loading and host F16 KV remained selected.
Reported spread was 11.17% and improvement 0%. Reuse avoided new
calibration. No stable speed advantage was demonstrated.

The Qwen check used a math prompt, context 512, eight requested tokens,
CUDA required, 7168 MiB RAM and 5632 MiB GPU limits. An explicit
`--profile-check` verifies identity even on a miss. There was no matching
Qwen profile in the pilot store and no inference. Windows discovery
took 473.75 ms and process wall was 4165.68 ms.

| Stage in ms | Stories restore | Qwen identity check |
|---|---:|---:|
| Profile lookup elapsed | 5.578 | 3626.25 |
| Model SHA-256 | 9.781 earlier | 3625.34 inside lookup |
| Executable SHA-256 | 0.341 | 0.380 |
| File operations | 0.448 | 0.157 |
| DPAPI decryption | 4.280 | 0 |
| Parsing | 0.174 | 0 |
| Eligibility | 0.005 | 0 |
| Remaining work | 0.329 | 0.374 |

Stories reused the already verified digest on the locked model handle.
Its earlier fixture verification is outside lookup. Delivery separately
spent 4.146 ms verifying dependencies within 6.229 ms of module setup.
Device init took 0.002 ms. From load start, first token took 23.97 ms
including 17.14 ms model load, 1.35 ms context and 5.44 ms prompt.

The new Qwen result isolates a full-model read and hash as the dominant
cost in this check. It cannot retrospectively partition 016 or establish
a speedup on a Qwen hit. Ordinary unrelated misses skip that read when
no legacy bucket, write or fixture rule requires it. A matching profile
still requires full identity verification across launches. Grouping
observations reduces DPAPI calls per configuration. The small samples
and different workloads do not establish faster decryption.

## Vulkan first token

023 measured 1979 ms from load start for a one-block Stories placement
against a displayed 128–1024 ms heuristic, including 1882 ms in prefill.
024 used the same engine family with all six blocks and output offloaded,
3072 MiB RAM, 1536 MiB GPU, context 128, batch/microbatch 128/128, flash
off, five prompt IDs and eight output tokens. The test probe issued
the same prompt twice in one worker. No warm-up preceded the first request.

| Stage in ms | First | Resident |
|---|---:|---:|
| Model load | 103.339 | retained |
| Context setup | 5.060 | retained |
| Prompt | 1124.217 | 1.177 |
| First token from request start in worker | 1232.677 | 1.377 |
| Subsequent decode | 290.320 | 4.193 |
| Worker completion | 1523.002 | 5.575 |

Before load, 973.68 ms included parent work (479.20 ms, including
478.82 ms discovery), inspection (11.86), planning (311.19), spawn
(22.16), modules (31.15 including 26.87 verification), device init
(113.10) and fresh resource checks. This gives about 2206.36 ms to
the first token including pre-load work. First minus load, context
and prompt leaves about 0.06 ms of residual work, without a separate
sampling timer. Wall time for the two-request process was 2716.50 ms.

First prompt and first decode dominate the difference. Pipeline or
shader preparation is plausible. These clocks cannot isolate that
work, GPU wake-up, driver caching or synchronization. The two benchmarks
also used different placements. Preserve analytical ranking and show
unknown cold first/total bounds for unmeasured Vulkan candidates. Avoid
deriving a universal penalty or a calibrated interval from these runs.

## Regression evidence

Release and Debug each passed 49/49 (14.70 s and 12.42 s) in
`build/m6e/{release,debug}-test.log`. The protected store test uses
separate processes and synthetic identities, including a changed boot
LUID. There was no physical reboot or driver replacement. Sandbox DPAPI
failure left no usable history. Tests under the normal Windows user
verified persistence, invalidation, interrupted writes, explicit removal
and legacy preservation. See [profile policy](../optimizer.md#persistent-profiles).
