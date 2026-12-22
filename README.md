# Miqos

Miqos is a hardware-aware optimizer for local LLM inference on Windows.
Its goal is to select the fastest practical configuration for a task,
a model and the resources the user authorizes. A reusable C++20 core
powers the current CLI.

**Pre-alpha.** Hardware profiling, GGUF inspection and offline planning
work without an engine. An optional pinned llama.cpp adapter runs a
single request on CPU or one discrete GPU. The planned GUI will be the
primary interface for non-technical users. The GUI, model download manager
and installer are still ahead. See the [core readiness assessment](docs/V1_CORE_READINESS.md).

## Why placement matters

A model can fit in video memory and still leave too little room for
context, compute buffers or other applications. Moving layers to the CPU
changes both memory pressure and transfer cost. A placement that decodes
quickly can also take longer to load than a short request justifies.

Miqos starts from a task, context including reply space, and explicit
RAM and GPU limits. It can rank local model variants, explain exclusions
and choose a configuration without requiring a layer count or backend
flag. Estimates remain uncertain, especially for cold GPU startup.

## Build on Windows

Use Windows 11 x64, Visual Studio 2022 Build Tools with Desktop development
with C++, Windows SDK 10.0.26100.0 and CMake 3.20 or later. Python 3.11+
enables additional offline tests. The benchmark scripts use Python 3.12.
Start in the checkout root in PowerShell. Use a fresh build folder.
The following build needs no model, GPU, inference SDK or credentials.

```powershell
cmake -S . -B build/dev -G "Visual Studio 17 2022" -A x64 -DMIQOS_LLAMA=OFF
cmake --build build/dev --config Release --parallel 3
ctest --test-dir build/dev -C Release --output-on-failure --no-tests=error
```

If CMake is missing from PATH, use the Visual Studio developer shell
or the [bundled CMake setup](AGENTS.md#build-on-windows). For Debug,
use `Debug` in both the build and test commands. To run the Python
benchmark checks independently, use `python -B -m unittest discover -s benchmarks -p "test_*.py"`.
[Windows CI](.github/workflows/windows-offline.yml) defines the offline
checks. Hosted execution is pending.

## Try it without weights

CTest generates a synthetic planning fixture. These steps inspect it and
ask for a CPU plan with a 4096 MiB ceiling. The fixture has no usable
language model. The recommendation describes a potential configuration.

```powershell
$cli = '.\build\dev\Release\miqos.exe'
$fixture = '.\build\dev\planner fixture-Release.gguf'
& $cli
& $cli engines
& $cli inspect $fixture
& $cli recommend --task chat --ram-mib 4096 --context 2048 $fixture
& $cli --help
```

The first command after the assignments takes a passive snapshot.
`engines` checks package availability. A file inventory alone cannot
prove that a backend will run. `inspect` reads the model directory and
checks metadata and tensor ranges. Supply several files to `recommend`
to compare eligible weight variants. Task labels, declared licenses and
precision are filters. Answer quality needs separate testing.

## Run a local model

Review [third-party terms](THIRD_PARTY_NOTICES.md) and
[execution safeguards](docs/execution.md) first. The following optional
setup downloads the pinned **b13361** CPU/Vulkan package and SDK under
`build/`. Only run it if you want those downloads. For NVIDIA CUDA,
also run `.\scripts\fetch-llama.ps1 -Cuda`. The regular build performs
no downloads. Keep the executable under the build tree shown here so
automatic package discovery can locate the sibling engine directories.

```powershell
.\scripts\fetch-llama.ps1
cmake -S . -B build/inference -G "Visual Studio 17 2022" -A x64 -DMIQOS_LLAMA=ON
cmake --build build/inference --config Release --parallel 3
```

Supply your own compatible local GGUF. This example uses an existing
Qwen2.5-Math-7B-Instruct Q4_K_M file. Change the path and choose caps
appropriate for your system. A positive GPU cap requests live budgets
and can wake a discrete GPU. Omit the GPU option for CPU-only operation.
The requested context includes up to 64 reply tokens.

```powershell
$cli = '.\build\inference\Release\miqos.exe'
$model = '.\models\Qwen2.5-Math-7B-Instruct-Q4_K_M.gguf'
& $cli run --task math --ram-mib 7168 --gpu-mib 5632 --context 4096 --tokens 64 --optimize instant --prompt "Find the sum of the first 43 positive odd integers and justify the formula step by step." $model
```

Use Ctrl+C to cancel. A short output limit can end an answer before
the result. Use `--prompt-file` for a local UTF-8 prompt instead of
putting private text on the command line. Keep personal data and
calibration evidence out of issues and pull requests.

## How selection works

```mermaid
flowchart TD
    CLI[CLI request] --> HW[Windows hardware snapshot]
    CLI --> GGUF[GGUF inspection]
    CLI --> Limits[Caps and reserves]
    HW --> Budget[Live memory budgets]
    Limits --> Budget
    Budget --> Plans[Feasible plans]
    GGUF --> Plans
    Engines[Engine and device evidence] --> Plans
    Plans --> Search[Optimizer]
    Profiles[Compatible local profiles] --> Search
    Search --> Guard[Fresh checks and worker supervision]
    Guard --> Worker[Isolated llama.cpp worker]
    Worker --> Output[Streaming output and measurements]
```

* **Discovery and budgets.** The core collects CPU topology, available
  RAM and DXGI adapters. Live Windows budgets and optional NVIDIA NVML
  telemetry refine availability. Caps default to zero. The planner
  reserves headroom and charges shared graphics memory to RAM.
* **Placement.** Candidates include CPU threads, GPU layers, KV-cache
  location and context. Weights, cache, buffers, runtime and commit
  requirements constrain feasibility. At execution the worker verifies
  dependencies and rechecks resources before loading.
* **Optimization.** Instant uses estimates and compatible saved
  observations. Quick and Deep can repeat the prompt locally for bounded
  trials. They can skip trials when expected savings are small. Deep
  allows a larger search. Local profiles use Windows DPAPI and bind
  measurements to model, executable, hardware, workload and configuration.
* **Experimental controls.** F16 is the ordinary cache. Optional
  [KV compression](docs/kv-cache.md) and [static MoE placement](docs/moe.md)
  can change answers. Quality failures keep Q4 keys disabled and MoE
  execution opt-in. [Optimizer details](docs/optimizer.md) describe
  costs, uncertainty and profile management.

## Evidence and limits

[Benchmark 025](docs/benchmarks/025-readiness.md) used Windows 11 x64,
an i9-14900HX, 15.73 GiB usable RAM, an RTX 4060 Laptop GPU, driver
617.71, AC power and b13361 Release. Production was frozen at `4152b8e`.
Each observation below has a limited scope.

| Measurement | Result | Boundary |
|---|---|---|
| Core working set | 9.55 MiB passive, 9.83 MiB after optional telemetry | One no-model probe, 20 samples per phase after settling. Temporary tree reached 38.08 MiB |
| Discovery | 15.60 ms passive, 1634.57 ms first live Windows query | One observation each. Live discovery missed the one-second target |
| Stories15M Q4_0 | All nine unseeded automatic selections chose CPU8, also the fastest manual median. Instant measured 3041 versus 3640 tok/s for manual CPU8 | Three rounds per arm, 1536 MiB RAM, CPU only, 128 context, 24 input and 32 output tokens. Overlapping ranges |
| Profile reuse | All three Instant lookups restored 14 samples each. Median wall 144.36 ms versus 137.25 ms without history | Same Stories workload. No demonstrated payback |
| Qwen2.5-Math-7B-Instruct Q4_K_M | Instant chose Vulkan with 23 threads at 45.32 tok/s. Fixed CUDA with eight threads reached 49.55 tok/s | One GPU-required round with NVML, 7168/5632 MiB RAM/GPU, full offload, 4096 context, 20 inputs and 64 outputs. All answers ended before the numeric result |

Cold launches include separate verification and loading costs. Decode
rates exclude the first output token. No universal performance ranking
follows. Earlier Ollama comparisons used different revisions and settings.
The [benchmark index](docs/benchmarks/README.md) separates development
measurements, independent evaluations and unrun standalone suites.

GPU execution evidence is concentrated on one NVIDIA laptop. Intel UHD
was enumerated. AMD and Intel GPU execution remain unverified. Other
limits include raw prompt formatting, incomplete task-quality evidence,
single-file execution and expensive model identity checks on large
profile lookups. See [memory accounting](docs/memory.md),
[GGUF support](docs/gguf.md) and [planning](docs/recommendations.md).

## Project status and participation

The [roadmap](ROADMAP.md) proceeds from inference validation to GUI
integration, model management and packaging. This source snapshot
precedes private alpha and stable end-user distribution.

Read [contributing](CONTRIBUTING.md) before proposing changes and
[security reporting](SECURITY.md) for private disclosure guidance.
Development includes AI-assisted work. **No project license has been
selected.** Public visibility alone does not grant an open-source license.
See [third-party notices](THIRD_PARTY_NOTICES.md) for separately supplied
components and models.
