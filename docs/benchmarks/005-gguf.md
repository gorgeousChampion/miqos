# Benchmark 005 — GGUF directory inspection

16 December 2026, commit `3805bb1`, Windows 11 x64 build 26300, Core
i9-14900HX, 15.73 GiB physical RAM, MSVC 19.44.35230, Windows SDK
10.0.26100.0, CMake 3.31.6-msvc6. The Release CLI occupied 121,344 bytes.
No inference engine or real model was used.

## Results

| Metric | Mixed Q4_K and F32 | Sparse F16 |
|---|---:|---:|
| Logical file bytes | 992 | 1,074,379,168 |
| Tensor count | 2 | 512 |
| Tensor payload bytes | 320 | 1,073,741,824 |
| First inspection (ms) | 0.1451 | 1.8968 |
| Warm minimum (ms) | 0.0474 | 1.6725 |
| Warm median (ms) | 0.0512 | 1.7250 |
| Warm p95 (ms) | 0.0591 | 1.7929 |
| Warm maximum (ms) | 0.0712 | 1.7984 |
| Process peak working set (bytes) | 4,399,104 | 4,636,672 |
| Final private commit (bytes) | 704,512 | 1,028,096 |
| Process read bytes across 21 inspections | 23,823 | 13,418,496 |

The first observation is the first open in a fresh benchmark process.
The OS file cache was uncontrolled and the CLI had inspected each file.
No physical cold-disk claim is made. The subsequent 20 operations reopen
and parse the same file. Timings use a steady clock and exclude rendering.
The median averages sorted values 10 and 11. The nearest-rank p95 is value
19. Memory and I/O counters include the benchmark process and buffering.

The large fixture contains 32,768 token strings, a 637,344-byte aligned
directory and 512 synthetic 1024 × 1024 FP16 matrices. Its sparse payload
has no meaningful weights. Across 21 opens the process read about 12.8 MiB,
consistent with directory-only reads plus buffering. A separate stream
test checks that the reader ends before or at the tensor data boundary.
These fixtures establish parser behavior and overhead on this machine.
Validation against independently produced real models remains open.

## Reproduction

Run from the repository root with the toolchain in [AGENTS.md](../../AGENTS.md).
Use a fresh filename on a sparse-capable Windows volume. The generator
refuses to overwrite an existing file. It runs separately from inspection.

```powershell
cmake -S . -B build/m3 -G "Visual Studio 17 2022" -A x64
foreach ($config in 'Release','Debug') {
    cmake --build build/m3 --config $config --parallel
    ctest --test-dir build/m3 -C $config --output-on-failure --no-tests=error
}
$dir = '.\build\m3\Release'
& "$dir\gguf_benchmark.exe" --create-fixture build/m3/sparse-1g.gguf
foreach ($file in 'build/m3/mixed fixture-Release.gguf','build/m3/sparse-1g.gguf') {
    & "$dir\miqos.exe" inspect $file
    & "$dir\gguf_benchmark.exe" $file
}
```

All 13 CTest cases passed in both configurations. The reader tests include
all 992 truncated prefixes of the small fixture, bad magic, malformed
metadata, unsupported versions and types, invalid split declarations,
duplicate entries, offset overlap, alignment, partial blocks, dimensions,
overflow, key ordering, mixed encodings and cache estimates. A separate
Release build with `BUILD_TESTING=OFF` also inspected the mixed fixture.
