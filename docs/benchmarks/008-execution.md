# Benchmark 008 — Controlled inference

Measured on 16 December 2026. Windows 11 build 26300 x64, Intel Core
i9-14900HX with 8 performance and 16 efficiency cores, 15.73 GiB usable
RAM, Intel UHD Graphics and an RTX 4060 Laptop GPU with 8 GiB nominal VRAM.
Intel driver 32.0.101.7088, NVIDIA driver 32.0.16.1771, MSVC 19.44,
SDK 10.0.26100.0. The source at measurement had the telemetry commit
`ab3c35d` plus the working-tree llama.cpp adapter, subsequently committed
as `285306c`. Power was AC at each recorded start and end.

## Paired trials

The original artifact is `build/m5/inference.csv`. It has 35 rows and
SHA-256 `739ca9919a968d671d9016710736f0cc8381f4303d19c10a5484056445343b25`.
Each case had one warm-up and three alternating pairs of fresh processes.
The fixed baseline uses the same b13361 API and placement with eight
threads. Miqos chose 23 threads in balanced mode. This controls engine,
model, cache, placement, prompt and token count while comparing threads.
There was no reboot or forced cold disk cache. The prompt is fixed in
`benchmarks/inference.ps1`. Every measured run produced the requested output.

| Model and placement | RAM / GPU cap (MiB) | Context requested / allocated | Layers on GPU | Cache | Input / output tokens |
|---|---:|---:|---:|---|---:|
| Stories CPU | 1536 / 0 | 128 / 256 | 0 | FP16 RAM | 12 / 32 |
| Stories full | 1536 / 2048 | 128 / 256 | 6 + output | FP16 GPU | 12 / 32 |
| Stories partial | 1536 / 580 | 128 / 256 | 1 | FP16 by layer | 12 / 32 |
| Qwen full | 8192 / 7000 | 2048 / 2048 | 28 + output | FP16 GPU | 24 / 64 |
| Qwen partial | 8192 / 3500 | 2048 / 2048 | 21 | FP16 RAM | 24 / 64 |

Stories is the 19 MB Q4_0 fixture. Qwen is the local Qwen2.5-Math-7B-Instruct
Q4_K_M file verified in [006](006-real-gguf.md). Qwen CPU exceeded the
available RAM allowance on this host, so the paired benchmark used the
two GPU placements. No settings were modified to force a CPU fit.

Values are medians. First token is measured inside the worker from the
start of model loading to emitting the first token. Wall time includes
engine verification, probes, cleanup and CLI exit. Prompt throughput is
input tokens divided by prefill time. Generation excludes the first token.

| Case | Threads | Load ms | First token ms | Prompt tok/s | Generation tok/s | Wall ms |
|---|---:|---:|---:|---:|---:|---:|
| Stories CPU | 8 | 17.04 | 24.88 | 1808.59 | 3771.61 | 125.32 |
| Stories CPU | 23 | 17.91 | 28.96 | 1376.92 | 1189.57 | 141.52 |
| Stories full | 8 | 63.91 | 1789.63 | 6.97 | 102.84 | 2537.18 |
| Stories full | 23 | 60.44 | 1778.87 | 7.02 | 103.82 | 2544.65 |
| Stories partial | 8 | 60.95 | 274.33 | 57.20 | 2447.65 | 739.25 |
| Stories partial | 23 | 62.59 | 344.29 | 42.70 | 1146.06 | 838.69 |
| Qwen full | 8 | 2586.56 | 4992.74 | 10.21 | 37.66 | 7276.98 |
| Qwen full | 23 | 2529.26 | 4942.48 | 10.12 | 38.10 | 7220.46 |
| Qwen partial | 8 | 2792.20 | 5151.44 | 10.04 | 14.33 | 10200.39 |
| Qwen partial | 23 | 2685.95 | 5252.69 | 9.46 | 12.76 | 10945.52 |

Eight threads were faster for CPU Stories and both partial-offload
cases. Full-offload Qwen was close between the two thread counts.
Full-offload Stories spent about 1.7 seconds in its first prompt path
despite a 12-token prompt. This interval includes backend work on the
first decode. Short prompts and three repetitions limit the conclusions.

## Memory

All values are MiB and medians of the 23-thread arm. Sustained values are
means of worker samples during generation in each trial. Host working set,
driver-accounted shared memory and private commit can overlap. Compare
columns individually. GPU peak uses sampled DXGI process usage. Windows
reports the process working set and commit high-water marks.

| Case | Estimated host / local / shared | Peak working set / local / shared | Sustained working set / local / shared | Peak commit |
|---|---|---|---|---:|
| Stories CPU | 445.73 / 0 / 0 | 40.63 / 0 / 0 | 40.59 / 0 / 0 | 53.50 |
| Stories full | 556.48 / 529.24 / 64 | 212.95 / 21.61 / 14.01 | 190.49 / 21.61 / 14.01 | 233.46 |
| Stories partial | 572.91 / 515.82 / 64 | 180.91 / 13.61 / 15.27 | 180.89 / 13.61 / 15.27 | 193.66 |
| Qwen full | 1276.33 / 4861.84 / 64 | 1176.57 / 4325.67 / 24.00 | 563.57 / 4325.67 / 24.00 | 4940.70 |
| Qwen partial | 2828.46 / 3379.47 / 64 | 1808.65 / 3123.17 / 55.75 | 1789.64 / 3122.67 / 52.82 | 4975.41 |

The first Qwen full load hit an allocation error with the original job
limit. Allowing for graphics backing commit under the existing RAM cap
enabled completion while keeping the resident limit. Qwen full retained
a median 6.92 MiB local usage after model unload and before worker exit.
That observation does not measure persistent VRAM after process exit.
The tiny-model estimates have ample margin. Short runs give few sustained
samples on the fastest paths, sometimes just the boundary samples.

## Power, temperature and cache

Across the measured GPU cases the NVML GPU temperature reached 63 °C,
reported draw reached 80.5 W and graphics clock readings spanned 420 to
2565 MHz including the 23-thread warm-up for partial Qwen. The reported
enforced limit varied from 55 to 80 W during the Qwen runs. The dynamic
range is observed telemetry, with no change to power settings by Miqos.
For 23-thread full Qwen the median early/late 31-token windows were
30.47 and 50.47 tok/s. Partial Qwen showed 12.00 and 13.58 tok/s.
These windows capture short-run behavior. Thermal equilibrium, battery
performance and a second hardware platform remain unmeasured.

A separate Qwen run at a 4910 MiB GPU cap and `--advanced --priority speed`
selected Q8_0 keys with FP16 values, full offload, 23 threads and 2048
context. Two runs completed 64 tokens each with about 4299 MiB peak
local usage and 26.14–27.01 tok/s. The small local-memory reduction and
slower generation are specific to these runs. Accuracy was not scored.

## Auxiliary overhead

The 32 MiB GGML copy benchmark ran one warm-up and 15 synchronous transfers
per operation. The final CPU write/copy/read medians were 16.60/16.40/15.04
GB/s. Vulkan write/copy/read were 10.46/38.68/5.99 GB/s. These figures
include transfer API and synchronization. Physical memory bandwidth is
unknown on this host. The executable is `build/m5/Release/transfer_benchmark.exe`.

Six fresh passive snapshots took 11.67–13.50 ms. Six NVML snapshots took
655.44 ms first and 36.91–38.31 ms subsequently. NVML process peak was
30.62 MiB during the first snapshot. The engine-enabled CLI was 301,568
bytes. Earlier Windows live queries exceeded one second. Idle CPU and RAM,
post-exit GPU memory and installer size remain unverified.

## Reproduce

Reuse the verified local artifacts and choose a fresh output filename.

```powershell
./benchmarks/inference.ps1 -MathModel $model -StoriesModel build/stories15M-q4_0.gguf |
    Export-Csv -NoTypeInformation build/m5/inference-new.csv
./build/m5/Release/transfer_benchmark.exe cpu build/engine-b13361
./build/m5/Release/transfer_benchmark.exe gpu build/engine-b13361
```

Release and Debug passed all 22 tests with Stories enabled. The offline
Release configuration passed all 20 tests. All three passed again on
17 December using the same binaries. CTest logs live under
`build/m5/Testing/Temporary/` and `build/m5-offline/Testing/Temporary/`.
Saved copies and resume verification output live under `build/m5/evidence/`.
