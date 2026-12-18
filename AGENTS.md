# Working on Miqos

## V1 scope freeze

Follow the remaining V1 sequence in ROADMAP.md. Prioritize a lightweight,
reliable hardware-aware application for non-technical users. Only genuine
correctness, security or safety defects justify independent scope expansion.
Record future ideas in RESEARCH_BACKLOG.md. Defer research integrations,
dependencies and abstractions solely for post-release features.

Read [HANDOFF.md](HANDOFF.md) and [DECISIONS.md](DECISIONS.md) at the start of every session. Compare the handoff's
next action with Git status and the latest local checkpoint. Repeat a
completed step only when the evidence is stale, the code changed, or the
handoff records a reason to rerun it.

## Interruption recovery

- Record important engineering decisions in DECISIONS.md as they are made.
  Include the rationale, rejected alternatives, version-specific backend
  semantics, supporting tests or measurements and what would justify
  revisiting the decision. Mark superseded decisions and link replacements.
  Keep temporary progress and next actions in HANDOFF.md.

- Update HANDOFF.md after each meaningful implementation, debugging,
  testing, or benchmark checkpoint. Update it before expensive operations
  and before context compaction when supported. Keep the current state,
  evidence, blockers, remaining acceptance criteria and exact next action
  concise. Replace stale details.
- Run `./scripts/checkpoint.ps1` at those checkpoints. Use `-Label <name>`
  to keep a named snapshot and `-Artifact <relative paths>` to reference
  additional evidence. Keep test and benchmark outputs in the ignored
  build tree across interruptions. Use distinct output paths for new runs
  and copy logs that CTest would overwrite before rerunning it.
- Commit coherent, verified changes incrementally. Stage only the intended
  files. Keep credentials, model weights, downloaded engine binaries and
  unrelated local edits out of commits. The script never stages or commits.
- See [recovery workflow](docs/recovery.md) for ignored snapshots and
  project-local Codex hooks. Maintain the handoff even when hooks are active.

Read [SPECIFICATION.md](SPECIFICATION.md) for the product contract and
[ROADMAP.md](ROADMAP.md) for the audit, sequence and current milestone.

## Before editing

- Check `git status --short --branch -uall`, staged and unstaged diffs, and
  recent history. Preserve local experiments, ignored SDK files and build trees.
- Confirm what the build actually links. A local header, an untracked probe
  or a historical timing report does not establish support.
- Ask the owner before destructive operations, major architectural changes
  or system-wide installations. Keep routine builds inside the repository.

## Build on Windows

Use Windows 11 x64, Visual Studio 2022 C++ Build Tools, Windows SDK
10.0.26100.0 (tested with the DXCore adapter memory queries) and
CMake. Use a fresh subdirectory of the ignored `build/` directory. Old root
caches can point to an earlier checkout. If the bundled CMake is off PATH,
run this in PowerShell for the current session.

```powershell
$vs = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools"
$env:Path = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$env:Path"
```

```powershell
cmake -S . -B build/dev -G "Visual Studio 17 2022" -A x64
cmake --build build/dev --config Release
ctest --test-dir build/dev -C Release --output-on-failure --no-tests=error
.\build\dev\Release\miqos.exe
.\benchmarks\profile.ps1
cmake --build build/dev --config Debug
ctest --test-dir build/dev -C Debug --output-on-failure --no-tests=error
```

Tests and the profiler benchmark are enabled by default. Configure a
separate build directory with `-DBUILD_TESTING=OFF` for the CLI alone.
The default benchmark is passive. Use `-Mode windows` for live budgets
and `-Mode nvml` for NVIDIA. The latter requires a working NVIDIA driver.
Live modes and the live CTest cases can wake discrete GPUs. No CUDA or
NVML SDK is required. See [resource limits](docs/memory.md) and
[benchmark 003](docs/benchmarks/003-memory-budgets.md) for the protocol.

Use `miqos inspect <file.gguf>` for directory inspection. CTest generates
small fixtures in the build directory. Keep real models out of Git. See
[GGUF support](docs/gguf.md) and [benchmark 005](docs/benchmarks/005-gguf.md)
for the sparse test protocol.

Use `miqos recommend --task math --ram-mib 4096 <file.gguf>` to plan
offline. A positive GPU cap requests live Windows budgets and may load
the system Vulkan runtime. Do not infer engine support from enumeration.
See [recommendations](docs/recommendations.md) for policy and capability
evidence, and [benchmark 007](docs/benchmarks/007-planning.md) for the
test-only `recommend_benchmark`. Keep synthetic calibration data in tests.

For execution, read [controlled inference](docs/execution.md). With owner
consent, `scripts/fetch-llama.ps1` acquires the pinned engine and SDK
locally. Reconfigure CMake after acquisition. The regular build never
downloads anything. Use `-DMIQOS_LLAMA=OFF` for an explicit offline build.
Pass `-DMIQOS_STORIES:FILEPATH=<absolute path>` to add the real CPU and
tamper-rejection checks. Never commit SDKs, engines, model files or prompts
from personal use. See [benchmark 008](docs/benchmarks/008-execution.md).

For opt-in Release calibration, see [benchmark 011](docs/benchmarks/011-calibration.md).
Use a fresh evidence folder unless resuming the identical protocol. Keep
the original probe executable for resume. The calibration scripts use
the test-only `build/m6b2/Release/calibration_probe.exe` by default.

## Engineering constraints

- Use C++20, standard extensions disabled and MSVC /W4. Keep collection,
  policy and presentation separate. Return structured results with the
  original error domain and code. Keep OS and vendor handles scoped.
- Use integer bytes internally and explicit units at presentation boundaries.
  Preserve incomplete GPU discovery and unknown capacity as distinct states.
  A working CPU-only path must survive optional provider failures.
- Keep hardware access read-only. Avoid background polling, persistent GPU
  allocations, automatic downloads and unnecessary dependencies. Treat model
  files, backend output and paths as untrusted input.

## Finishing a milestone

- Build and exercise the affected paths, including failures. Run automated
  checks in Debug and Release when available. Measure performance in Release.
- Keep measurement code out of the shipping CLI. Record the revision,
  machine, workload, warm-ups, sample count, statistics and limitations under
  `docs/benchmarks/`. Mark unmeasured targets explicitly.
- Update the roadmap with evidence. Review the diff, stage only intended
  paths and check `git diff --cached --check`. Commit each verified milestone
  separately. Report remaining failures or missing hardware coverage.
