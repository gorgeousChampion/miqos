
# Benchmark 001 — CPU and RAM Profiler

Date: 2026-12-15

## Environment

- OS: Windows 11
- CPU: Intel Core i9-14900HX
- GPU: NVIDIA RTX 4060 Laptop, 8 GB VRAM
- Installed RAM: 16 GB
- Compiler: MSVC
- Language: C++20
- Build configuration: Release

## Results

| Metric | Result |
|---|---:|
| Executable size (uninstrumented) | 29 KiB |
| Minimum CLI lifecycle | 4.06 ms |
| Median CLI lifecycle | 4.21 ms |
| Mean CLI lifecycle | 4.36 ms |
| Maximum CLI lifecycle | 6.10 ms |
| Minimum profiling latency | 0.013 ms |
| Median profiling latency | 0.014 ms |
| Mean profiling latency | 0.0154 ms |
| Maximum profiling latency | 0.019 ms |
| Median peak working set | 4.121 MiB |
| Maximum peak working set | 4.129 MiB |
| Median private committed memory | 0.676 MiB |
| Maximum private committed memory | 0.688 MiB |

## Methodology

- CLI lifecycle: PowerShell Measure-Command.
- One warm-up followed by 15 executions.
- Isolated profiling: std::chrono::steady_clock.
- Memory: K32GetProcessMemoryInfo.
- Five instrumented Release executions.

## Limitations

- Measurements are from a single development machine.
- Only CPU and RAM profiling are implemented.
- Memory measurements include temporary instrumentation.
- Working set includes shared resident memory.
- Private committed memory is not private resident RAM.
- Persistent idle resource consumption is not measured.
- Executable size excludes required runtime libraries.
- Results must not be extrapolated to the complete application.
