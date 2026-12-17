# Miqos handoff

## Current state

Milestone 5, controlled llama.cpp execution, is implemented and locally
verified. Milestone 6 awaits a separate request. Implementation commits
are `ab3c35d` (telemetry), `21aaed9` (recovery), and `285306c` (execution).
The documentation commit containing this handoff follows them. The
current HEAD and status are in `build/checkpoints/latest.json`. The
owner's pre-existing `.gitignore` edit and ignored NVML header are local.

## Completed and verified

- Recovery drill passed on 17 December 2026. A fresh PowerShell process
  recovered the next action and the 35-run CSV. It verified PostToolUse
  throttling, PreCompact and Stop commands from a subdirectory. Live event
  delivery still depends on client hook trust.
- Pinned the official b13361 Windows x64 Vulkan package and matching C headers.
  The optional worker verifies each DLL against a pinned SHA-256, loads
  explicit dependencies, and uses a locked model handle. It checks fresh
  process-specific budgets, streams tokens, and supports cancellation.
- Windows and optional NVML probes record power and thermal state when
  available. Calibration keys distinguish platform, AC state and power limits.
- Release and Debug each passed 22 tests, including real CPU Stories
  generation and tampered DLL rejection. The separate offline Release build
  passed 20 tests. Rechecked on 17 December without rebuilding. See the
  `20261217-104102-*.log` reports under `build/m5/evidence/`.
- Existing `build/m5/inference.csv` has 35 runs including five warm-ups.
  On this host Qwen generated at 38.10 tok/s with full offload and 12.76
  tok/s with partial offload as median results. CPU Stories and Qwen partial
  were faster with the fixed eight-thread reference than with 23 threads.
  The CSV includes timings, memory and power samples. Preserve it. See
  [benchmark 008](docs/benchmarks/008-execution.md) for measurements and
  [controlled inference](docs/execution.md) for operational details.

## Build commands

Run from the repo root. Use the Visual Studio bundled CMake on PATH as
described in AGENTS.md. Engine and test model already exist locally.

```powershell
cmake -S . -B build/m5 -G "Visual Studio 17 2022" -A x64 -DMIQOS_STORIES:FILEPATH="$PWD/build/stories15M-q4_0.gguf"
cmake --build build/m5 --config Release --parallel
ctest --test-dir build/m5 -C Release --output-on-failure --no-tests=error
cmake --build build/m5 --config Debug --parallel
ctest --test-dir build/m5 -C Debug --output-on-failure --no-tests=error
```

## Constraints and failures

The first full Qwen load failed because the original job limit treated WDDM
backing commit as resident RAM. The revised worker separately bounds
resident RAM, private commit and GPU segments. Debug initially crashed
when a Debug CRT stream was passed to the release DLL. The worker now
creates and closes that stream through the release UCRT. The final
integration tests passed with both fixes.

Execution is experimental and supports one raw completion at a time.
The validated GPU runs use one discrete NVIDIA adapter. Integrated GPU
execution, MoE, battery testing, long thermal trials and a Qwen CPU run
above the live RAM allowance remain outside the measured cases.

## Next action

No outstanding Milestone 5 acceptance work. The original automatic Git
approval review hit its usage limit. It succeeded on resumption and the
verified changes were committed. Follow the next authorized scope and
carry forward the experimental execution limits recorded above.
