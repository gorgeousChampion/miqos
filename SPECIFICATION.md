# Miqos product specification

Miqos aims to be an open-source Windows application for local LLM inference.
The [pre-alpha source](README.md) is awaiting project license selection. A user
chooses a task and resource preferences. Miqos should select and run the
fastest practical configuration that meets those needs without requiring
manual backend flags. [ROADMAP.md](ROADMAP.md) tracks implementation status.

## User contract

1. Collect a local hardware snapshot on demand. Explain missing information
   in ordinary language. Keep CPU and RAM results useful when a GPU is absent
   or a driver query fails.
2. Accept a task, required context including room for the response, RAM and
   VRAM caps, responsiveness preference and resources to reserve for other
   workloads. Show defaults and allow the user to change them.
3. Recommend a compatible model, quantization, engine, CPU/GPU placement,
   offloaded layers, KV-cache format and placement, and context length.
   Explain expected memory use, trade-offs and the basis for the choice.
4. Distinguish estimates from measurements. If nothing fits, explain the
   limiting constraint and offer alternatives. Never silently shorten a
   required context, lower the task quality requirement or override a cap.
5. Recheck available resources before launch. Support cancellation, release
   resources on exit and surface failures with a safe recovery option.

## Design boundaries

- Start on Windows 11 x64. Share a C++20 core between the CLI and eventual
  GUI. Keep UI formatting and command-line parsing outside the core. The GUI
  will become the primary experience. Keep the CLI for reproducible runs.
- Keep Windows CPU, RAM and DXGI discovery vendor-independent. Add optional,
  read-only NVIDIA, AMD and Intel capabilities progressively. Correlate
  measurements with the correct adapter. Enumeration alone establishes
  neither compute compatibility nor available VRAM.
- Begin with GGUF models and llama.cpp. Isolate engine capabilities, launch
  options, cancellation and measurements behind a backend boundary. Keep
  engine-specific flags out of the selection policy. Evaluate additional
  engines on identical workloads before adopting them.

## Selection and validation

- Filter by task suitability, model license and availability, backend and
  device compatibility, required context and minimum acceptable quality.
  Document the evidence for task and quality labels.
- Account for weights, KV cache, working buffers, runtime overhead and
  safety margin in bytes. Bound each budget by both the user cap and live
  headroom after reservations. Use checked arithmetic. Count shared system
  memory once. Do not pool unrelated adapters or assume dedicated capacity
  is free. Skip placements that cannot be bounded safely.
- Rank feasible candidates for the task. Interactive work prioritizes
  time to first token and smooth generation. Batch work prioritizes
  throughput. Respect foreground responsiveness and concurrent workloads
  in both cases. Use stable tie breaking and report uncertainty.
- Compare like-for-like prompts, output lengths, context, quality and
  resource limits. Measure prefill, generation, first-token latency and
  peak RAM/VRAM. Record failures and variability. Prefer a new engine only
  when repeatable gains exceed run-to-run noise within the same constraints.

## Safety and privacy

Keep prompts, profiles and model data local by default. Require user consent
for downloads or external sharing. Validate file sizes, metadata, tensor
ranges and arithmetic before allocation. Load trusted binaries from explicit
locations and pass arguments without shell interpretation. Bound trials,
handle resource pressure and clean up after errors. Never alter clocks,
voltages, power limits, drivers or system protections to improve performance.

## Performance targets

| Metric | Goal | Measurement boundary |
|---|---:|---|
| Core idle RAM | < 30 MiB | Resident core after settling, no model loaded |
| GUI and core idle RAM | Ideally < 100 MiB | Combined resident footprint without double counting |
| Idle CPU | < 0.5% | Aggregate process CPU time over elapsed time and logical processors |
| Persistent VRAM overhead | Approximately zero | Process GPU allocations after unload versus before use |
| Startup | < 2 s | Process launch to usable interface |
| Hardware profiling | < 1 s | Complete hardware snapshot including enabled providers |
| Installer | < 50 MB | Distributed package excluding models and engines |

Use Release builds. Report cold and warm observations separately where
available. Include the machine, driver and build details relevant to each
measurement. For idle checks record the settling time, sampling interval
and duration. CLI lifetime, peak process memory and executable size cannot
establish GUI startup, idle footprint or installer size.
