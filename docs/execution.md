# Controlled llama.cpp inference on Windows

Miqos runs a single bounded completion through its llama.cpp b13361 worker.
The adapter covers CPU and single discrete Vulkan or NVIDIA CUDA placements, including
partial offload, with FP16 keys and values by default. See
[experimental cache pairs and capacity](kv-cache.md) for the tested CPU,
CUDA and Vulkan combinations and consent controls.

`run` defaults to [Instant selection](optimizer.md) across installed,
verified packages. Specify both `--backend` and `--engine-dir` for the
original manual path. Adding `--optimize`, `--objective` or `--requests`
enables automatic selection within those restrictions. Quick and Deep
skip new trials by default. Provide the expected number of identical
requests to assess whether protected reuse can justify a comparison.

Use `miqos engines` to inspect package dependencies without probing
drivers or loading an engine. [Backend selection and recovery](benchmarks/023-backends.md)
covers the distinction between file presence, estimated compatibility,
verification and successful inference. An automatic dense F16 request
may retry one other API after a verified GPU initialization failure.
Fixed backend selection and GPU requirements remain binding.

## Loading and transfers

Ordinary copy loading remains the default without qualifying measurements.
Use `--memory copy` to exclude loading alternatives. With a fixed b13361
CPU or CUDA backend and F16 cache, `--memory mmap` requests the entire
read-only file view. With CUDA, `--memory pageable` instead uses copy
loading and disables the backend's pinned host staging in that worker.
These manual requests fail if unavailable. An explicitly requested
`--lock-mib N` with manual mmap authorizes locking only the whole view
up to N MiB (1 to 32) inside the existing working-set allowance.
A declined lock leaves the mapping unlocked. Automatic tuning never
locks memory. See [022](benchmarks/022-memory.md) for controls,
limitations and reproducible measurements.

## Acquire and build

With download consent, run `./scripts/fetch-llama.ps1` from the checkout.
It verifies the [official b13361 archive](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13361),
extracts only the allowlisted DLLs into `build/engine-b13361`, and checks
the pinned headers and DLLs against the repository manifest. CMake
verifies the headers and makes a local copy for the Windows x64 adapter.
The build makes no network requests. The planner and inspector are
available without engine assets. Configure with `-DMIQOS_LLAMA=OFF` to
disable execution explicitly.

For CUDA, `./scripts/fetch-llama.ps1 -Cuda` retrieves the official
b13361 CUDA 12.4 package and its runtime archive, about 780 MB combined.
Obtain consent for this download. The script keeps them under
`build/engine-b13361-cuda`. The same SDK headers and Miqos binary serve
both GPU backends. Use `--backend cuda --engine-dir build/engine-b13361-cuda`
with the usual RAM and GPU caps. The CUDA worker loads only verified
dependencies and matches CUDA's PCI identity to the selected Windows
adapter. Without a usable GPU plan, a run may select CPU if the caller
allows it. `--require-gpu` excludes CPU, including during recovery.

```powershell
cmake -S . -B build/m5 -G "Visual Studio 17 2022" -A x64
cmake --build build/m5 --config Release --parallel
./build/m5/Release/miqos.exe run --engine-dir build/engine-b13361 --task math --ram-mib 8192 --gpu-mib 7000 --require-gpu --context 2048 --tokens 64 --prompt "Find the sum of the integers from 1 to 100. Solution:" "$model"
```

Use `--nvml` for optional NVIDIA telemetry. Omit the GPU cap and
`--require-gpu` for CPU execution. Use Ctrl+C to cancel. Context includes
the prompt and requested reply. Execution accepts one local GGUF on a fixed
drive and one sequence. It uses raw prompts, greedy decoding and a maximum
of 2,048 output tokens. Provide either `--prompt` text or `--prompt-file`
with local UTF-8 text up to 1 MiB. The tokenizer rejects a prompt that
leaves insufficient room for the reply. The adapter currently excludes multipart files
and integrated GPU plans. MoE requires explicit consent via one of the two modes below.
Automatic Flash Attention trials are
limited to full CUDA offload with standard FP16 device KV. The
`--task completion` entry is reserved for the approved Stories fixture
identified by SHA-256. It leaves the regular model license policy in force.

## Experimental automatic MoE

Use `--moe-auto` to let Miqos choose the CPU and GPU split. This opts
into possible answer changes. The [numerical controls](benchmarks/020-moe-auto.md)
found retrieval failures even with exact requested tensor placement.
There is no automatic MoE path for quality priority or validated-only
requests. Use a compatible single-file model with separate output weights.
The same tensor audit, resource ceilings and worker isolation apply.

~~~powershell
$model = '.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
.\build\m6d2c\Release\miqos.exe run --moe-auto --ram-mib 7168 --gpu-mib 3500 --context 512 --tokens 24 --prompt "The first prime number is" --no-history $model
~~~

Instant is the default. Quick and Deep retain the usual cost checks and
protected history. See the [selection policy](moe.md#automatic-static-search).
Only a comparable, resource-safe incumbent can replace a measured winner.
If the remaining allowance cannot cover that plan the request stops.
The manual placement switches below are mutually exclusive with this mode.

## Controlled static MoE

Use `--moe-static --backend cpu|cuda` with an explicit RAM cap. CUDA
also needs a positive GPU cap. It uses the pinned package location
by default. Optional `--gpu-blocks G` fixes the number of transformer
blocks on GPU, with the output added separately. `--cpu-expert-blocks N`
keeps routed projections from blocks 0 through N minus 1 on CPU.
Include the entirely CPU blocks when counting N. Without exact flags
the static planner searches eligible placements under the caps.
Only FP16 KV, a single local GGUF with separate output weights and one
sequence are supported. Auto tuning, persistent history, Vulkan MoE,
individual-expert placement and dynamic expert caching are outside this path.

```powershell
$model = '.\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
.\build\m6d2b\Release\miqos.exe run --moe-static --backend cuda --gpu-blocks 16 --cpu-expert-blocks 8 --ram-mib 7168 --gpu-mib 3500 --context 512 --tokens 24 --prompt "The first prime number is" --details $model
```

In the first prompt graph, the pinned callback inspects persistent
weight-buffer handles. Every tensor must match its name, encoding,
byte extent and expected buffer type. The worker withholds generated
tokens until this check passes and reports counts by role and device.
The locked model handle and verified DLLs follow the normal job and
live-budget checks. With no exact placement flags, one lower-offload
retry is available after a verified pre-load GPU budget reduction.
The retry keeps backend, adapter, context and cache precision. Exact
placement failures, crashes and runtime cancellations stop the request.

See [019](benchmarks/019-moe-execution.md) for actual allocation,
throughput, retrieval failures and standalone benchmark commands.

## Worker and resource checks

- The parent opens the model with read sharing only and passes the file
  handle and arguments through a private shared-memory channel. The worker
  starts from the same Miqos executable with an explicit system working
  directory, restricted inherited handles and a small environment. No
  shell interprets the prompt, paths or generated text.
- The worker locks and verifies the whole selected DLL set before loading.
  With at least two threads it hashes the largest CUDA DLL concurrently
  with the rest. Each new worker repeats all SHA-256 checks. It uses the system
  loader search for OS dependencies, checks required ABI exports, verifies
  the CPU backend score and matches the selected GPU adapter to the
  installed backend's PCI address. It confirms the parent's unique PCI
  address, LUID and device IDs against fresh Windows discovery before load.
  It checks cache block sizes and reads
  the allocated context. It opens the engine stream through the release
  UCRT so both Miqos configurations can use the official release DLL.
- Immediately before loading, it checks new RAM and GPU headroom inside
  the worker against the original plan and user reserves. A Windows job
  object limits process count and private commit. The commit screen
  includes potential WDDM graphics backing. The runtime samples resident
  RAM and process-local and non-local graphics use against the tighter
  snapshot allowances. This sampling can miss transient driver allocations.
  [WDDM backing store](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/sharing-backing-store-with-kmd)
- A lower known GPU allowance during worker preflight can trigger one new
  worker on the same GPU with fewer blocks and the reduced cap. The parent
  samples fresh headroom before replanning. The retry
  keeps context and cache precision, and repeats verification and resource
  checks. Load failures, runtime cancellations and crashes do not retry.
  [Benchmark 010](benchmarks/010-integrity.md) covers the CUDA host buffer
  change. [Benchmark 011](benchmarks/011-calibration.md) verifies live
  Qwen partial offload and documents the optional calibration scripts.
- The worker releases its model and context on exit. The supervisor propagates
  failures, checks completion and cancels a worker that stalls or exceeds a
  limit. It gives cancellation a three-second grace interval, then terminates
  the job if needed. Process termination also handles parent loss. The job
  controls resources and lifetime within the current user account. Use trusted
  model files and system drivers.

The CLI unloads automatically when a completion ends. Ctrl+C cancels an
active run and releases the worker. The test-only resident probe uses
one worker for up to three fixed prompts, clears KV between requests and
then unloads. No model service, idle polling or calibration runs at startup.

## Hardware context

Windows identifies the host platform and AC state. CPU data includes core
classes and OS-reported maximum, current and limited clocks. These values
can differ from measured boost behavior. A GPU deployment classification
uses the host and adapter topology where available. Discrete, integrated
and detachable adapters are tracked separately. Miqos derives no power
limit from the GPU name. [Platform role](https://learn.microsoft.com/en-us/windows/win32/api/powerbase/nf-powerbase-powerdetermineplatformroleex)
[CPU power information](https://learn.microsoft.com/en-us/windows/win32/power/processor-power-information-str)

Supported Windows drivers may report GPU memory clock, temperature and
maximum bandwidth. Optional NVML adds enforced power limit, draw, graphics
and memory clocks and temperature for a matched NVIDIA adapter. Unavailable
fields remain unknown. The calibration key includes platform, AC state,
CPU clock limits, GPU power limit and reported bandwidth. Optional in-run
samples and early and late throughput capture the conditions of a trial.
The probes are read-only. [Windows adapter performance](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_adapter_perfdata)
[NVML queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
