# Miqos development roadmap

**Current position** — 6F bounded validation is complete. The
[V1 core assessment](docs/V1_CORE_READINESS.md) supports beginning 7A
after authorization. Private alpha and distribution remain blocked.
The [025 smoke](docs/benchmarks/025-readiness.md) covers three CPU
rounds, one full GPU round and two diagnostics. The remaining competitive
cases have standalone commands. Production remains frozen at 4152b8e.

Steps 0–5 have functional verification on Windows 11
x64. [Offline recommendations](docs/recommendations.md) combine the
[resource limits](docs/memory.md) with [GGUF inspection](docs/gguf.md).
All shipped plans are experimental. First live memory queries can exceed
one second. [Controlled inference](docs/execution.md) has single-sequence
CPU, discrete Vulkan and NVIDIA CUDA coverage. The original 6A competitive
matrix is complete. 6B.2 verified the capped Qwen placement, reduced verification
time and exercised opt-in calibration. 6C.1 added bounded automatic
selection and local history. 6C.2 measured independent regret and verified
the automatic 3500 MiB case. 6C.3 separated cold and resident estimates,
diversified candidates and bounded calibration by expected reuse.
6C.4 completed [held-out validation](docs/benchmarks/015-heldout.md).
6C.5 verified [targeted corrections](docs/benchmarks/016-reliability.md)
and cross-process GPU record reuse. GPU ranking under fluctuating power
and request-level cost recovery remain unproven. 6D.1 adds opt-in
KV-cache precision and context planning. The bounded 4K runs established
cache savings and exposed a Q4-key quality failure. Larger contexts still
need approved long-context models and runtime evidence. 6D.2A adds
[MoE inspection and heterogeneous planning](docs/moe.md). 6D.2B adds
[controlled static MoE execution](docs/execution.md#controlled-static-moe)
for compatible single-file models on CPU and CUDA. 6D.2C adds
[opt-in placement search and numerical controls](docs/benchmarks/020-moe-auto.md).
6D.2D independently [checked the frozen optimizer](docs/benchmarks/021-moe-validation.md)
on two new retrieval prompts. Production default MoE selection remains
blocked on quality.

## Repository audit, 16 December 2026

The starting point was `main` at `fc8f6f1`, matching the local tracking ref
`origin/main`. The checkout contained eight tracked files and five commits.

| Commit | Change |
|---|---|
| `8043d9c` | Initial Windows CPU and RAM profiler |
| `3931343` | Miqos rename, C++ extensions disabled and MSVC /W4 |
| `acc29a9` | Structured results, topology validation and first benchmark |
| `4e39d44` | Removal of temporary profiling instrumentation |
| `fc8f6f1` | DXGI enumeration and CLI graphics report |

The original CMake project (minimum 3.20) built a single C++20 executable
linked with DXGI. CPU and RAM failures propagate through `HardwareResult`.
The CPU path checks x86/x64 features and OS vector state, counts logical
processors and groups physical cores by efficiency class. ARM enum values
exist but the implementation requires x86 intrinsics. GPU enumeration
skips software adapters, reports IDs, LUIDs and memory capacities, and
keeps partial results with warnings. The CLI prints a snapshot and exits.

A fresh x64 Release build in `build/audit-baseline` succeeded with CMake
3.31.6-msvc6, MSVC 19.44.35230 and Windows SDK 10.0.26100.0. The CLI
returned zero on Windows build 26300, reporting an i9-14900HX with 24 cores
and 32 logical processors, 15.73 GiB usable physical RAM, Intel UHD Graphics
and an RTX 4060 Laptop GPU. CTest listed zero tests. The existing `build/`
cache referenced the old LocalAI path. Neither pre-existing build was used
as evidence.

The [original benchmark](docs/benchmarks/001-cpu-ram-profiler.md) covers
CPU and RAM only. The audited Release executable was 40,960 bytes. One
warm-up and 20 fresh processes with output redirected gave a median CLI
lifetime of 23.99 ms and a maximum of 30.19 ms on this host. These figures
include launch, DXGI, formatting and exit.

Local work at audit time included an unstaged ignore rule, an ignored NVML
header, untracked `gpu_nvml` sources and an empty `tests/nvml_probe.cpp`.
The probe attempts to load the system DLL and count NVIDIA devices. It was
outside the build and supplied no per-adapter memory measurement. Preserve
this work separately and review SDK provenance and distribution terms
before integrating it.

There was no live VRAM budget, model parser, recommendation policy, engine,
inference benchmark, GUI, installer, CI configuration, README or project
license at the time of the audit. The owner has since approved the
[MIT License](LICENSE) for Miqos-owned source code.

## Milestones

Each row has a separate verification point. Record Release measurements and
commit verified changes independently. See [SPECIFICATION.md](SPECIFICATION.md)
for the selection rules, safety boundaries and resource targets.

| Step | Deliverable | Exit evidence |
|---|---|---|
| 0. Audit | Reproduce the starting build and document the product contract | Complete above, including live CLI and test inventory |
| 1. Profiler baseline | Share existing profiler code across CLI and test targets. Add CTest and a separate benchmark | Complete. Three checks passed in both Debug and Release, including simulated GPU failures. [Benchmark 002](docs/benchmarks/002-dxgi-profiler.md) separates snapshot time from CLI lifetime |
| 2. Resource budgets | Per-adapter OS budgets, optional NVML, shared RAM and separate engine checks | [Benchmark 003](docs/benchmarks/003-memory-budgets.md) and [review 004](docs/benchmarks/004-memory-review.md) cover the hybrid laptop and warm/cold observations. AMD and multiple discrete GPUs still need hardware validation |
| 3. GGUF inventory | Inspect local GGUF metadata, tensor sizes and context. Estimate dense FP16 KV storage | [Benchmark 005](docs/benchmarks/005-gguf.md) covers malformed files, mixed quantization and a sparse 1 GiB payload. [Validation 006](docs/benchmarks/006-real-gguf.md) checks independent Qwen and Llama files |
| 4. Offline recommendations | Combine task and quality metadata with budgets, engine capabilities and weight, buffer and KV estimates | [Benchmark 007](docs/benchmarks/007-planning.md) records 18 checks in both builds, full and partial Qwen plans, planning overhead and remaining limitations. MoE, AMD and external competition have synthetic coverage |
| 5. llama.cpp execution | Run verified b13361 in a bounded worker and record power-aware results | [Benchmark 008](docs/benchmarks/008-execution.md) covers CPU Stories, full and partial offload on both models, predicted and observed memory and a fixed llama.cpp reference. Release and Debug each passed 22 tests |
| 6A. CUDA and competitive baselines | Integrate CUDA and compare direct llama.cpp, isolated Ollama and Miqos | [Benchmark 009](docs/benchmarks/009-competitive.md) records 156 attempts, matched and unmatched settings, and the CUDA partial memory limitation |
| 6B.1. Integrity and prediction | Check first use against residency, correct GPU placement and host memory estimates | [Benchmark 010](docs/benchmarks/010-integrity.md) covers 30 requests, all 12 historical failures, Stories CUDA partial execution and 24 checks in both builds |
| 6B.2. Hardware calibration | Verify Qwen partial with sufficient RAM, measure safe overhead reductions and run bounded calibration | [Benchmark 011](docs/benchmarks/011-calibration.md) covers two 3500 MiB successes, 15 startup trials, nine GPU and 12 CPU trials, matched idle windows, resume and 24/24 tests in both builds. Qwen CPU, battery and other machines remain unmeasured |
| 6C.1 Automatic optimization | Implemented and smoke tested | [Instant, Quick and Deep](docs/optimizer.md) with live feasibility checks, bounded trials and protected history. [012](docs/benchmarks/012-optimizer.md) records corrections, memory limits and deferred coverage |
| 6C.2 Independent evaluation | Complete on the Windows test laptop | [Frozen protocol](docs/benchmarks/013-plan.md) and [013](docs/benchmarks/013-validation.md) cover cold regret, calibration cost, resident comparisons and the automatic capped case. No matched win over default Ollama established |
| 6C.3 Workload-aware correction and adaptive calibration | Implemented and development tested | [Stage costs and trial policy](docs/optimizer.md), [014](docs/benchmarks/014-adaptive.md). Benchmark 013 is now development data |
| 6C.4 Independent evaluation | Completed, targets missed | [015](docs/benchmarks/015-heldout.md) covers cold regret, resident comparisons, capped placement and calibration cost on fresh prompts |
| 6C.5 Optimizer reliability and calibration economics | Implemented and smoke tested | [016](docs/benchmarks/016-reliability.md) covers history gates, incumbent protection, calibration admission and standalone suites |
| 6D.1 KV-cache compression and long-context planning | Implemented for verified dense cache profiles with explicit consent and bounded prompt files | [Capability matrix](docs/kv-cache.md) and [017](docs/benchmarks/017-kv.md) record 25 sealed observations, exact cache accounting, quality failures and 4K CUDA execution. 8K through 128K planning is synthetic. TurboQuant remains outside the pinned adapter |
| 6D.2A MoE architecture inspection and heterogeneous memory planning | Implemented for explicit shard groups and uniform packed Llama, Qwen2 MoE and Qwen3 MoE layouts | [018](docs/benchmarks/018-moe.md) covers 27 synthetic capacity scenarios, host overrides, memory and commit constraints, and later model candidates. Real expert allocation, performance and quality remain unverified |
| 6D.2B Controlled heterogeneous MoE execution | Implemented opt-in static CPU and CUDA placement with tensor verification | [019](docs/benchmarks/019-moe-execution.md) records 7 OLMoE smoke trials including 2048 and 3500 MiB GPU caps. Quality differences block default selection |
| 6D.2C | Implemented experimental automatic static MoE optimization and numerical validation | [020](docs/benchmarks/020-moe-auto.md) covers 11 direct controls and three Instant budgets. Explicit consent required. No quality-validated default |
| 6D.2D | Independent heterogeneous inference validation | [Frozen 021 protocol](docs/benchmarks/021-plan.md) and [17-job smoke](docs/benchmarks/021-moe-validation.md). Direct replay agreed, exact compliance failed, and ten requests did not justify calibration. Remaining matrix is standalone |
| 6D.3 | Guarded memory mapping, locking and transfer optimization | [022](docs/benchmarks/022-memory.md) records four matched pairs and three mapping refusals. Copy remains the incumbent. No live locking or large CUDA mapping claim |
| 6D.4 | Backend selection, compatibility and integration | [023](docs/benchmarks/023-backends.md) covers passive package inventory, automatic selection, verified CPU/Vulkan/CUDA smoke, external evidence and bounded recovery. Optional NVML exceeded the idle memory target in 023 |
| 6E | Persistent profiles and overhead reduction | [024](docs/benchmarks/024-profiles.md) covers protected cross-process reuse, verification timing, isolated vendor snapshots and Vulkan first use. Debug and Release 49/49 each. Full model hashing and occasional slow live discovery remain |
| 6F | [Core validation and V1 readiness](docs/V1_CORE_READINESS.md) | [Frozen protocol](docs/benchmarks/025-plan.md) and [025](docs/benchmarks/025-readiness.md). Debug and Release 49/49 each, independent offline Release 30/30. No confirmed P0. CPU target misses, slow live discovery, uncertain quality and incomplete GPU matrix remain |
| 7A | GUI design and implementation | Planned. Start with shared request validation, progress, streaming, cancellation and terminal cleanup per the [integration requirements](docs/V1_CORE_READINESS.md#7a-integration-requirements) |
| 7B | Model discovery, downloads and management | Planned |
| 7C | Packaging, installer and release testing | Planned |

**V1 scope freeze.** This sequence is fixed through 7C. Prioritize a
lightweight, reliable hardware-aware local application for non-technical
users. Limit independent expansion to genuine correctness, security or
safety fixes. Defer other technologies and supporting abstractions to
the [post-release research backlog](RESEARCH_BACKLOG.md).

Across steps 2–6, add vendor-specific probes only where they resolve an
observed gap. Check NVIDIA, AMD and Intel independently and label untested
devices. A machine with two visible adapters does not validate multi-GPU
inference. Review major architecture choices with the owner before implementation.
