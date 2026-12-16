# Benchmark 003 — Live GPU memory and resource budgets

Measured on 16 December 2026 using the CLI and core at `2e33300` and the
benchmark sources accompanying this report. See [resource limits](../memory.md)
for the accounting rules.

## Environment

- Windows 11 build 26300 x64, PowerShell 5.1, Core i9-14900HX, 15.73 GiB
  physical RAM reported by Windows
- Intel UHD Graphics driver 32.0.101.7088 and NVIDIA GeForce RTX 4060 Laptop
  driver 32.0.16.1771
- CMake 3.31.6-msvc6, MSVC 19.44.35230, SDK 10.0.26100.0, x64 Release
- Balanced mode, 4096 MiB RAM cap, zero extra reserves. Both live modes use
  a 6144 MiB GPU cap. Passive mode has a zero GPU cap.

## Timing

Each row covers 20 fresh processes after one discarded warm-up. All times
are milliseconds. The snapshot includes resource policy evaluation.

| Mode | Measurement | Min | Median | p95 | Max |
|---|---|---:|---:|---:|---:|
| Passive | Snapshot | 9.52 | 9.76 | 9.99 | 10.30 |
| Passive | CLI lifetime | 22.80 | 23.91 | 30.92 | 42.90 |
| Live Windows | Snapshot | 10.70 | 11.86 | 104.19 | 107.26 |
| Live Windows | CLI lifetime | 23.75 | 25.96 | 112.30 | 119.19 |
| Live with NVML | Snapshot | 31.29 | 38.50 | 39.21 | 43.75 |
| Live with NVML | CLI lifetime | 45.71 | 47.39 | 58.63 | 62.56 |

**The first live Windows snapshot took 1651.50 ms**, exceeding the
one-second profiling goal. The separate pre-warm-up observations were
9.92 ms passive, 1651.50 ms Windows and 48.11 ms NVML, in that order.
These were not controlled cold boots. NVML followed the Windows run and
could benefit from an already active GPU. Earlier instrumentation also
showed long waits in the discrete adapter budget query. GPU power state
was not independently measured. The passive path avoids process budget
queries, polling and NVML initialization.

## Memory

Values in MiB are for the benchmark process. Working set includes shared
pages. Private commit includes pages that may be nonresident.

| Mode | Median peak working set | Max peak | Median post-query working set | Median private commit |
|---|---:|---:|---:|---:|
| Passive | 9.385 | 9.426 | 9.385 | 1.914 |
| Live Windows | 9.379 | 9.398 | 9.375 | 1.906 |
| Live with NVML | 30.395 | 30.461 | 30.367 | 21.139 |

The NVML process still exceeded 30 MiB immediately after the query returned.
These short-lived measurements cannot establish settled idle RAM, CPU or
persistent VRAM. NVML stays opt-in. The Release CLI was 72,192 bytes. A
same-session rerun of the [previous build](002-dxgi-profiler.md) measured
9.32 ms median profiling, 9.371 MiB median peak working set and 40,960
executable bytes. Small timing differences can include system noise.

## Live validation

With `--nvml --ram-mib 4096 --gpu-mib 7200 --reserve-ram-mib 512 --reserve-gpu-mib 256`
one snapshot gave these results in MiB.

- Windows had 5626 available. After the RAM reserve and 1024 margin, the
  host allowance was 4090.
- Intel shared residency was 929. The integrated option allowed 3834
  combined for host and GPU after protecting the extra GPU reserve.
- NVIDIA local OS budget was 7188, Miqos process usage was zero and
  adapter-wide dedicated residency was 4. NVML reported 8188 total, 232
  used including reserved and 7956 free. The OS limit bound the estimate.
  Subtracting 256 reserve and 512 margin gave 6420 for inference.
- A separate `nvidia-smi` cross-check showed 8188 total, 7956 free, zero
  allocated and 232 reserved. The v1 NVML used counter includes that reserve.

Eight CTest cases passed in Debug and Release. Tests include simulated
missing NVML, failed initialization and reads, reversed identical cards,
ambiguous PCI matches, absent and partial GPU results, changing budgets,
low RAM, shared allocations, explicit zero, invalid options and overflow.
A separate Release build from a Git archive without the ignored SDK header
or test targets also returned the NVML reading. AMD and multiple discrete
cards still need physical testing.

During development the runner rejected intermittent zero-length CLI output
with exit code zero. The CLI now explicitly flushes and checks stdout, and
the runner reports output length on failure. Six consecutive Windows runs
and the reported three-mode suite passed after those changes. The root cause
was not isolated. Failed runs were discarded in full.

## Reproduction

With [CMake on PATH](../../AGENTS.md), run at the repository root.

```powershell
cmake -S . -B build/m2 -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
foreach ($config in 'Release','Debug') {
    cmake --build build/m2 --config $config --parallel
    ctest --test-dir build/m2 -C $config --output-on-failure --no-tests=error
}
foreach ($mode in 'passive','windows','nvml') {
    .\build\m2\Release\profile_benchmark.exe $mode
    .\benchmarks\profile.ps1 -BuildDir build/m2/Release -Mode $mode | Format-List
}
```

The [runner](../../benchmarks/profile.ps1) measures redirected CLI launch
through exit with a .NET stopwatch. The [probe](../../benchmarks/profile.cpp)
times one snapshot and budget computation using a steady clock, then reads
process memory counters. Each pre-warm-up line contains milliseconds, peak
working set bytes, private commit bytes, adapter count and current working
set bytes. The median averages sorted samples 10 and 11. The nearest-rank
p95 is sample 19. The runner rejects incomplete discovery and memory warnings.
Use the NVML mode only where a working NVIDIA provider is expected.
