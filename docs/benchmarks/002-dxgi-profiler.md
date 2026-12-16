# Benchmark 002 — Windows CPU, RAM and DXGI profiler

Measured on 16 December 2026. The profiler and CLI sources are unchanged
from `fc8f6f1`. The benchmark uses the static `miqos_core` target introduced
alongside this report. No NVML code, model or inference engine was loaded
by Miqos.

## Environment

- Windows 11 build 26300, x64, Windows PowerShell 5.1
- Intel Core i9-14900HX, 24 physical cores, 32 logical processors
- 15.73 GiB total physical memory reported by Windows
- Intel UHD Graphics, driver 32.0.101.7088
- NVIDIA GeForce RTX 4060 Laptop GPU, driver 32.0.16.1771
- CMake 3.31.6-msvc6, MSVC 19.44.35230, Windows SDK 10.0.26100.0, Release

## Results

| Measurement | Minimum | Median | p95 | Maximum |
|---|---:|---:|---:|---:|
| CLI lifecycle (ms) | 23.411 | 25.681 | 27.891 | 29.415 |
| Hardware snapshot (ms) | 9.058 | 9.377 | 9.649 | 9.685 |
| Probe peak working set (MiB) | 9.352 | 9.359 | 9.375 | 9.383 |
| Probe private commit (MiB) | 1.891 | 1.906 | 1.922 | 1.930 |

The CLI executable was 40,960 bytes. All timed snapshots completed below
the one-second profiling target on this machine. Both adapters were present
throughout the probe run.

## Reproduction

Use revision `47904d0` for the original runner. Later revisions also
measure budget calculation and expose additional query modes.

From the repository root with CMake on PATH (see [AGENTS.md](../../AGENTS.md)),
run the following commands in PowerShell.

```powershell
cmake -S . -B build/dev -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build build/dev --config Release
ctest --test-dir build/dev -C Release --output-on-failure --no-tests=error
.\benchmarks\profile.ps1 | Format-List
```

The [runner](../../benchmarks/profile.ps1) discards one warm-up per
executable and measures 20 sequential fresh processes per executable.
The median averages the two middle samples. The nearest-rank p95 is the
19th sorted value. Incomplete discovery invalidates the run.

- The CLI timer uses a .NET stopwatch around process start through exit,
  with stdout and stderr redirected. This includes formatting and shutdown.
- The [probe](../../benchmarks/profile.cpp) times a single
  `detect_hardware()` call with `std::chrono::steady_clock`, including DXGI
  initialization. It then samples process memory with
  `K32GetProcessMemoryInfo`. The working set peak includes shared pages
  through that point. Private commit can include nonresident pages.

## Scope

These are warm-system observations on one laptop. The two executables run
separately. Differences from the audit run or the earlier CPU/RAM benchmark
cannot be attributed to any single change. Cold startup, persistent idle
RAM, idle CPU, VRAM overhead, GUI readiness, installer size and inference
performance remain unmeasured. The tests simulate missing and partial GPU
results at the provider boundary. They do not exercise a failing driver.
