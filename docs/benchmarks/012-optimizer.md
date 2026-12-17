# 012 · Automatic selection and idle memory

17 December 2026. Windows 11 x64 build 26300, i9-14900HX (8P + 16E,
32 logical), 15.73 GiB usable RAM, hybrid Intel UHD and RTX 4060 Laptop
GPU, driver 617.71, AC. VS 2022 MSVC 19.44.35230, SDK 10.0.26100.0,
Python 3.12.15, llama.cpp b13361. Release CLI size 455,680 bytes.
The pilot and idle probes used 83ca713. Final selection results use
the runtime committed in 8b63937. See [policy and limits](../optimizer.md).

## Reproduction

With the verified local packages and fixtures already present, use the
[Windows build environment](../../AGENTS.md). Run history tests under
a Windows account with working DPAPI. The restricted environment here
could not persist protected history. Stories used the normal account.
The runner expects the indicated build directory. Keep previous output
and choose new output paths for an independent run.

```powershell

$stories = "build/stories15M-q4_0.gguf"
cmake -S . -B build/m6c1 -G "Visual Studio 17 2022" -A x64 "-DMIQOS_STORIES:FILEPATH=$PWD/$stories" "-DMIQOS_QWEN:FILEPATH=$model"
cmake --build build/m6c1 --config Release
ctest --test-dir build/m6c1 -C Release --output-on-failure --no-tests=error
python -B benchmarks/optimizer.py --suite stories --model $stories --out build/m6c1/new-stories
python -B benchmarks/optimizer.py --suite qwen --model $model --out build/m6c1/new-qwen
./build/m6c1/Release/idle_benchmark.exe
python -B benchmarks/optimizer.py --suite idle --model $stories --out build/m6c1/new-tree
```

The runner locks the benchmark, checks the fixture hash, power source,
idle state and available RAM, and saves each case separately. Resume
with the same output folder and matching protocol. Each command below
delivered once with no discarded warm-up. Workers start fresh, OS cache
state uncontrolled. Wall time covers process launch through exit.
Search includes history and trial workers, excluding initial discovery,
inspection and final delivery. First token for delivery starts at model
load. Trial first token starts at supervision and trial total includes
cleanup. Decode rates use the intervals after the first token. All
deliveries succeeded without fallback.

## Stories on CPU

Q4_0, “Once upon a time”, 5 input and 16 output tokens, context 128
(padded to 256), 1,536 MiB RAM limit, generation objective. Six feasible
choices. Each row continued the same history in `stories-final`.

| Mode and budget | New trials | Reused | Threads | Search ms | Wall ms | First token ms | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Instant | 0 | 0 | 23 | 0.805 | 237 | 57.161 | 728.336 |
| Quick 6 s | 7 | 0 | 23 | 1166.35 | 1471 | 68.043 | 611.344 |
| Deep 10 s | 4 | 7 | 8 | 756.808 | 960 | 41.124 | 1647.736 |
| Instant again | 0 | 11 | 8 | 6.042 | 203 | 49.295 | 2367.648 |

Peak worker working set was 39.9–40.5 MiB and commit 52.5–53.5 MiB.
For matching output, the 23-thread trials decoded 15 intervals in
11.7611, 18.8438 and 22.4276 ms. Eight unpinned threads took 5.8216,
9.8153 and 8.0231 ms. Even the slowest eight-thread trial finished
more than 5% faster than the fastest 23-thread trial.
Median rates were 796.0 and 1869.6 tok/s, a **low
confidence** 134.9% improvement within the search. Challenger range
divided by median was 0.498. These short samples cannot establish
independent speedup or regret.

The pilot in `stories` retained all 13 protected observations (7 Quick,
6 Deep). Its spread threshold rejected even separated ranges of
12.77–22.60 versus 4.28–7.45 ms. The correction allows a switch with a
5% gap across the entire observed ranges. The changed executable has
its own 11 observations. No pilot records were migrated.

## Qwen 7B Q4_K_M

Raw math fixture from the benchmark runner, 46 input and 32 output
tokens, context 4096, RAM cap 8192 MiB, GPU cap 7000 MiB, balanced
objective, optional NVML enabled. Both `qwen-final` deliveries used
Vulkan, 28 blocks plus output on device, FP16 device KV, batch and
microbatch 128, Flash Attention off and eight host threads.

| Mode | Search ms | Wall ms | First token ms | Prefill ms | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Instant | 0.406 | 10752 | 6995.974 | 2571.606 | 33.030 |
| Quick 22 s | 12865.2 | 22201 | 7722.817 | 2639.312 | 33.270 |

Of 457 proposals, Instant excluded 349 and retained 21 after pruning.
Quick excluded 338 and retained 24. Its one trial reached 55 °C and
power varied from 70.643 to 78.691 W. The optimizer rejected that
sample and kept the estimate. Peak worker working set was about
1180 MiB, local GPU memory 4467.4 MiB and shared GPU memory 25 MiB.
The pilot Instant used one host thread even at full offload and took
17643 ms wall, 5886.857 ms prefill and 20.332 tok/s decode. Conditions
varied between runs, so the thread correction cannot explain any
specific fraction of the difference.

Available RAM was 3611 and 3657 MiB at launch. The separate 3500 MiB
CUDA cap with 256 output tokens requires 5300 MiB available for the
smoke screen. It stayed deferred. [011](011-calibration.md) records
the previous controlled placement. [013](013-validation.md) subsequently
verified automatic capped delivery when the RAM screen passed.

## Unloaded footprint

The test processes settle for one second then collect 20 samples spaced
200 ms apart per phase (about 4.1 seconds). CPU uses process ticks
divided by elapsed time and logical processor count. Separate working
set, private commit and mapped image measurements overlap.

| Test process and phase | Median working set MiB |
|---|---:|
| Idle probe at entry | 6.60 |
| After passive discovery | 9.62 |
| After Windows queries | 9.63 |
| After optional NVML | 31.22 |
| Calibration probe after Stories worker exit, no NVML | 10.95 |
| Calibration probe with NVML at entry | 6.66 |
| Same probe after Stories worker exit | 31.49 |

The standalone NVML phase recorded 22,171,648 bytes private commit and
31,563,776 image bytes. With the benchmark harness (`tree/idle.json`)
the unloaded parent recorded 22,380,544 private bytes, 31,711,232 image
bytes and 12,099,584 shareable resident bytes. The separate console host
used another 7.18 MiB. The inference worker had exited. The standalone
probe reported 0.0000% CPU and the no-NVML worker probe peaked at 0.012%.

Optional telemetry took these probes above the 30 MiB core target.
The earlier 60.7/85.5 MiB tree readings were not reproduced and their
full cause remains unresolved. The CLI exits after delivery and installs
no service. These probe holds are test-only. Sustained unloaded VRAM,
GUI, installer, isolated startup and subsecond profiling targets were
not verified here.

## Regression evidence

Release and Debug each passed 26/26. Release also passed the targeted
`optimizer.policy` rerun after adding full-offload host thread and
one-thread limit assertions. Logs under `build/m6c1` include
`checked-Release-last.log`, `checked-Debug-last.log`, `host-test-last.log`,
`idle.log` and `idle-worker.log`. Preserve CTest logs before switching
configurations. Repeat the build and CTest commands with Debug for the
second configuration.
