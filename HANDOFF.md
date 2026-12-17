# Miqos handoff

## Current state

Milestone 6A is complete. CUDA integration is at `9b5a810`, the benchmark
runner at `225e965` and the measured teardown revision at `cca28f2`.
The [benchmark report](docs/benchmarks/009-competitive.md) and this handoff
close the milestone. Current HEAD and outstanding paths are in
`build/checkpoints/latest.json`. The owner's `.gitignore` edit remains
local. Begin automatic tuning only under a new authorized milestone.

## Verified evidence

- The approved official b13361 CUDA 12.4 package and runtime matched their
  published SHA-256 digests. They are under `build/engine-b13361-cuda`.
  The separate worker verified the explicit DLLs and PCI identity of the
  RTX 4060 Laptop GPU. CPU and Vulkan use the existing paths.
- Release and Debug each passed 22 checks. CUDA vendor filtering and
  CPU fallback have regression coverage. Build with the Visual Studio
  bundled CMake and the existing verified SDK and Stories file.
- All 156 benchmark attempts are saved in `build/m6a/matrix/trials/`.
  `summary.json` contains statistics. The 144 successful runs produced
  256 tokens including warm-ups. Controlled prompts evaluated 46 and
  1931 tokens. Default Ollama used 74 and 1959 because of its template.
  Pilot logs remain under `build/m6a/smoke{1,2,3}/trials/`.
- Miqos full CUDA produced 46.85 and 47.20 tok/s median on short and long
  prompts. Direct full CUDA had lower application latency at 10.63 and
  12.57 s, versus 12.70 and 13.87 s for Miqos. The original
  `build/m5/inference.csv` retains its verified SHA-256.

## Reproduce or resume

```powershell
cmake -S . -B build/m6a -G "Visual Studio 17 2022" -A x64 -DMIQOS_STORIES:FILEPATH="$PWD/build/stories15M-q4_0.gguf"
cmake --build build/m6a --config Release --parallel
ctest --test-dir build/m6a -C Release --output-on-failure --no-tests=error
cmake --build build/m6a --config Debug --parallel
ctest --test-dir build/m6a -C Debug --output-on-failure --no-tests=error

$model = "$HOME\.ollama\models\blobs\sha256-7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091"
$ollama = (Get-Command ollama).Source
python -B benchmarks/competitive.py --model $model --ollama $ollama --out build/m6a/matrix
```

The same output folder skips recorded attempts. Use a fresh folder for
new measurements. Do not delete or rewrite the original artifacts.

## Limits and recovery notes

- All 12 Miqos CUDA partial attempts stopped under the 3500 MiB cap after
  about 1454–1458 MiB of non-local usage was sampled. Direct CUDA logged
  a 1378.12 MiB CUDA_Host model buffer for the placement. CUDA's pinned
  host footprint needs its own estimate before partial planning can be
  promoted. The user cap and runtime guard stayed in force.
- The Ollama pilot's hard link was denied. A verified private GGUF copy
  and the `manifests-v2` path worked. b13361 uses `--load-mode none`
  for the direct server. `--no-mmap` was rejected.
- A teardown race stopped the original matrix at 11 attempts. A bounded
  idle wait let it resume without repeating them. Completed matrices
  bypass device probes on subsequent resume.
- Fresh-process benchmark differences include runner build, startup,
  Flash Attention and thread policy. Warm server behavior remains
  unverified. Some NVIDIA samples near 590 W are unreliable and were
  kept in raw data.

## Next action

The Milestone 6A acceptance work is complete. Preserve both benchmark
sets. The next separately authorized scope can address CUDA's non-local
memory estimation and use the measured baselines for calibration.
