# Benchmark 007 — Offline planning

16 December 2026, commit `718f9d0`. Windows 11 build 26300, Core i9-14900HX,
15.73 GiB physical RAM, Intel UHD Graphics 32.0.101.7088 and NVIDIA GeForce
RTX 4060 Laptop 32.0.16.1771. MSVC 19.44.35230, SDK 10.0.26100.0, x64
Release. These are planning costs. No inference engine or weights were
loaded. There are no measured generation speeds, task scores or engine peaks.

## Verification

All 18 CTest cases passed in both Release and Debug. The final runs took
3.75 and 1.61 seconds respectively. The separate `BUILD_TESTING=OFF`
Release build produced a 223,232-byte CLI. A manual mixed-input check
skipped an invalid file, reported the input number and returned a CPU
recommendation for the valid fixture.

The policy suite passes generated GGUFs through the real reader, then uses
controlled hardware, capabilities and budgets. It covers disjoint RAM and
shared memory, changing availability, three vendors, missing or ambiguous
probes, mixed tensor sizes, tied outputs, partial and full offload including
the final projection, cache location and precision, MoE placement, missing
metadata, unsupported layouts, overflow, hard quality and context limits,
thread reserves, ranking, synthetic external competition and stale timings.
The external data and AMD adapter are synthetic. [Validation 006](006-real-gguf.md)
records the independent GGUF checks before implementation. Both inventories
were rechecked after extending the parser.

## Timing protocol

From a Release build, use a local copy of the Qwen2.5-Math-7B-Instruct
Q4_K_M file described in validation 006.

```powershell
.\recommend_benchmark.exe cpu $model
.\recommend_benchmark.exe gpu $model
.\miqos.exe recommend --task math --context 2048 --prefer-context 4096 --ram-mib 8192 --gpu-mib 7000 $model
```

Each benchmark starts one new process. It takes one hardware snapshot,
reads one model directory and in GPU mode performs one Vulkan probe.
It times the first planner call, then 100 more with the same inputs.
No printing or input discovery is included in the planner interval.
Median averages the two middle samples and p95 uses nearest rank.
Balanced mode, one sequence, no extra reserves. CPU mode sets the GPU
cap to zero. The GPU run matched two adapters.

| Stage in ms | CPU only | GPU enabled |
|---|---:|---:|
| Hardware, first call | 9.7587 | 1652.06 |
| GGUF inspection | 16.4298 | 16.914 |
| Vulkan capability query | skipped | 92.638 |
| First planning call | 0.0311 | 0.0855 |
| Warm planning minimum | 0.0136 | 0.0623 |
| Warm planning median | 0.01405 | 0.0632 |
| Warm planning p95 | 0.0146 | 0.0677 |
| Warm planning maximum | 0.0183 | 0.1207 |
| Feasible / evaluated | 0 / 2 | 74 / 234 |

CPU alone could not fit this model after reserves. The live Windows
snapshot exceeded the one-second profiling target before Vulkan discovery.
The first-call observations have uncontrolled cache and driver state.

Separately, PowerShell 5.1 timed each fresh CLI process through exit with
stdout captured, using the command above and then a zero GPU cap. Each
series reports the first invocation separately, followed by ten immediate
invocations. All 22 returned nonempty reports. These are process timings,
including shell overhead. No reboot or forced cold disk cache was used.

| CLI lifetime in ms | First | Next 10 min | Median | Max |
|---|---:|---:|---:|---:|
| GPU enabled | 1773.10 | 126.46 | 129.25 | 133.07 |
| CPU only | 41.72 | 33.20 | 35.09 | 118.25 |

## Working set

Windows process counters in bytes. Peak is cumulative for that process.

| Mode and stage | Peak working set | Current working set | Private bytes |
|---|---:|---:|---:|
| CPU before planning | 10,149,888 | 9,641,984 | 1,892,352 |
| CPU after planning | 10,149,888 | 9,691,136 | 1,892,352 |
| GPU before Vulkan | 10,002,432 | 9,674,752 | 1,982,464 |
| GPU after Vulkan | 39,919,616 | 30,457,856 | 19,210,240 |
| GPU after planning | 39,919,616 | 30,498,816 | 19,210,240 |

The GPU process peaked at 38.1 MiB during discovery and was at 29.1 MiB
after planning. The loader and instance are scoped to the probe. Driver
residency after return needs study in a longer-lived host. This short-lived
CLI cannot establish idle RAM or CPU, persistent VRAM, GUI startup or
installer size. Keep those targets open.

## Example outputs under pressure

Two more detailed CLI calls included the Stories file as the second input.
Both selected experimental llama.cpp Vulkan on NVIDIA, 23 threads,
4,096 tokens and FP16 cache. The figures below are **estimated** requirements
rounded up. RAM already includes 64 MiB of non-local staging.

| GPU cap | RAM allowance | GPU blocks | Output / cache | RAM | VRAM | Highest budget use |
|---|---:|---:|---|---:|---:|---:|
| 7,000 MiB | 4,225 MiB | 28 / 28 | GPU / GPU | 1,341 MiB | 5,002 MiB | 75.9% |
| 3,500 MiB | 4,234 MiB | 21 / 28 | CPU / RAM | 3,033 MiB | 3,408 MiB | 99.2% |

The tighter cap triggered a headroom warning. Other applications can
invalidate either estimate. Neither the CPU nor integrated graphics fit
those snapshots. Stories lacked a license label. Strata lacked a matching
pack profile. The CLI also returned nonzero with explanations for
`--validated-only` and for a 1 MiB RAM cap. Real AMD hardware, additional
model families, MoE engine behavior, actual peak allocations and performance
comparisons remain unverified.
