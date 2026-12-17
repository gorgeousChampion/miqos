# Benchmark 011 — Verification, calibration and residency

17 December 2026, Milestone 6B.2. Baseline `9a1a12c`, execution `09a2db8`,
calibration `747df8d`. Windows 11 x64 build 26300, MSVC 19.44.35230,
SDK 10.0.26100.0, Release, Python 3.12.15. Mobile i9-14900HX, 8 P and
16 E cores, 32 logical processors, 15.73 GiB usable RAM, Intel UHD and
RTX 4060 Laptop GPU, NVIDIA 617.71, AC. Windows reported 2200 MHz for
both CPU maximum and limit. These readings do not measure boost.

Same Qwen2.5-Math-7B-Instruct Q4_K_M, b13361 packages and Ollama 0.40.21
as [009](009-competitive.md). Single sequence, greedy raw text, context
4096, FP16 K/V, Flash Attention disabled, batch and microbatch 128 unless
specified. Miqos used 8192 MiB RAM and 7000 MiB GPU caps unless specified,
balanced margins, required GPU for GPU cases and optional NVML on those
runs. No discarded warm-ups. OS file caches, driver state, background
work and laptop power management varied. No settings changed.

## Where startup time went

Three fresh processes per row, sequential groups in table order. Short
46-token prompt, 32 outputs, 23 threads, all 29 layers on CUDA 12.4.
Each stage is a separate median in ms. Module setup includes verification.
Pre-load spans entry through the worker guard. First token adds load,
context, prefill and first output to pre-load. Process time includes exit.
Independent medians need not add up.

| Variant | SHA-256 | Modules | Identity wait | Backend init | Fresh check | Pre-load | First token | Process |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6B.1 | 1289 | 1402 | 545 | 126 | 30 | 2289 | 7929 | 9089 |
| Concurrent CUDA verification | 722 | 866 | 558 | 140 | 21 | 1886 | 7205 | 8287 |
| Plus parent PCI reuse, retained | 652 | 771 | <0.01 | 643 | 46 | 1723 | 7086 | 8110 |
| Also overlap Windows discovery, discarded | 601 | 726 | <0.01 | 689 | 21 | 1678 | 7078 | 8117 |
| Also overlap requested NVML discovery, discarded | 715 | 858 | <0.01 | 647 | 29 | 1708 | 7026 | 7986 |

Baseline verification ranged from 1114 to 1544 ms. Concurrent verification
alone took 597–1078 ms. Each file was already hashed once per process.
One additional task hashes the 793,328,640-byte ggml-cuda DLL while the
main thread verifies the rest, including the two cuBLAS DLLs. Hold the
directory and read-only file locks and check every selected digest before
loading in dependency order. Use no cross-process trust cache. The first
timer counted individual digest checks. The new timer measures elapsed
verification including parallel work, file opens and scheduling.

The retained version took 629–1068 ms for verification and 1574–2413 ms
pre-load versus 2141–2951 ms pre-load originally. Median pre-load fell
about 25%. Most of the 532–586 ms lookup cost reappeared in CUDA startup.
Treat the first-use cost as unresolved. The extra overlapping discovery
attempts did not consistently improve the combined path. The worker now
selects by the parent's PCI identity, then independently checks hardware
and current availability after initializing the backend. Optional NVML
first runs in the worker at this fresh check. The parent still consults
it when requested. See [decisions](../../DECISIONS.md). The groups are
small, ordered samples and cannot isolate a driver cause.

## Bounded screen

One process per case, eight threads. Each evaluated a 180-token prompt
twice with fresh KV, generating 32 tokens each time. The first request
warms the model. The second supplies this table. Generation counts the
31 intervals after token one. The power column gives observed minimum
and maximum enforced limits in W, rounded here. Maxima were 55–65 °C
across the nine trials. Clocks and power varied even on AC.

| Initial case | TTFT ms | Prefill tok/s | Decode tok/s | Total ms | W |
|---|---:|---:|---:|---:|---:|
| CUDA | 102.9 | 1770 | 48.27 | 745 | 62–76 |
| CUDA 5000 MiB, host KV | 367.1 | 513 | 34.12 | 1276 | 55–80 |
| Vulkan | 128.3 | 1463 | 50.47 | 742 | 70–80 |
| CUDA 128/64 | 115.8 | 1574 | 49.90 | 737 | 77–80 |
| CUDA 64/64 | 128.0 | 1425 | 49.47 | 755 | 65–80 |
| CUDA Flash Attention | 95.8 | 1902 | 50.90 | 705 | 58–80 |
| Vulkan Q8_0 keys, FP16 values | 199.0 | 924 | 35.93 | 1062 | 55–80 |

Vulkan KV fell from 224 to 171.50 MiB with Q8_0 keys. CUDA partial
placed 26 blocks plus output on GPU. CPU/GPU weights were 576.77/3883.68
MiB. Device and shared peaks were 4022 and 146 MiB. All 18 screen
requests had identical output IDs. This only tests a short prefix.

The design is bounded at 11 initial settings plus two repeats each for
up to two comparable CUDA cases. Only baseline CUDA matched its initial
power conditions at selection time. Its repeats took 750 and 746 ms with
different power limits, recorded separately. No winner established.
Four Qwen CPU cases were deferred at 4938–4954 MiB available versus the
7400 MiB preliminary screen. We used the approved Stories15M Q4_0 fixture
to exercise thread and core-class controls separately.

Three fresh processes per Stories setting, reversed order on round two.
Each made two 5-token requests with 16 outputs, context 128 padded to
256. All 24 outputs agreed. Resident medians follow. Process affinity
was read back after pinning and again at completion. Masks select one
logical processor per physical core. Unpinned processes could run on
all 32 logical processors. No per-thread residency trace was taken.

| CPU case | Mask | TTFT ms | Prefill tok/s | Decode tok/s | Total ms [range] |
|---|---|---:|---:|---:|---:|
| 4 threads | unrestricted | 0.74 | 7364 | 3417 | 5.13 [4.94–5.21] |
| 8 threads | unrestricted | 0.83 | 6510 | 2922 | 5.97 [4.53–6.36] |
| 4 P cores | 0x55 | 1.50 | 3484 | 3236 | 6.14 [5.28–12.74] |
| 4 E cores | 0xF0000 | 1.86 | 2859 | 1031 | 16.95 [15.36–18.74] |

The tiny workload is sensitive to scheduling. No CPU package temperature
or power measurement was available. Do not extrapolate these rates to
Qwen. Battery, desktop, other drivers and multi-GPU cases remain unmeasured.

## Capped Qwen

Initial available RAM was 4239 MiB. A later snapshot showed 5362 MiB,
then dispatch saw 5133 MiB and deferred both attempts. Resume saw 5327
and 5479 MiB. The 5300 MiB preliminary threshold allows for worker
startup above the 4783 MiB parent estimate. Both normal worker checks
passed. Neither attempt required a retry. No caps or reserves changed.

At 3500 MiB GPU, 23 threads, both fresh launches offloaded **15 blocks
plus output** (16/29). The logs show 2021.01 MiB CPU and 2439.44 MiB CUDA
weights, 224 MiB FP16 CPU KV, 34.75 MiB CUDA compute, 67.25 MiB host
compute and 0.58 MiB host output. Both processed 46 prompt tokens and
generated 256. Prefill took 377–398 ms, application first token 6.72–7.05 s,
generation 13.28–13.53 tok/s and process lifetime 25.98–26.65 s.

| Memory in MiB | Host | Local GPU | Shared GPU |
|---|---:|---:|---:|
| Plan | 3455 | 3126 | 304 |
| Worker peaks | 2787–2788 working set | 2570 | 146 |

Commit peaked at 5438–5440 MiB including possible graphics backing.
The separate GPU maxima sum to 2716 MiB. The 20 ms sampler can miss
transients. This closes the live case from [010](010-integrity.md).
A real change in pressure triggering a lower-placement retry remains
untested. Both capped outputs matched each other. Against full CUDA's
first request below, wording diverged at token 135. Both reached 5050.
Thread counts and placement differed. No general quality claim follows.

## Warm resident requests and unload

One additional session per engine fills the idle measurement gap in
[010](010-integrity.md). Retain its two earlier controlled sessions
per engine as separate supporting evidence. Eight threads, all 29 layers
on CUDA, raw 46/1931/45 prompt tokens, 256 outputs each. First request
warms the model. The long prompt is the first of its shape. The short
variant begins with a different token. Miqos clears KV, Ollama logged
zero initial cached tokens on each. Ollama used its CUDA 13 runner.
Miqos measures inside the worker, Ollama includes loopback streaming
for TTFT and wall time. Use 255 intervals divided by measured decode
seconds for both. Ollama API duration boundaries may differ slightly.

| Warm request | TTFT ms | Prefill ms | Prefill tok/s | Generation tok/s | End-to-end ms |
|---|---:|---:|---:|---:|---:|
| Miqos long | 1045 | 1043 | 1852 | 48.35 | 6319 |
| Ollama long | 5266 | 5138 | 376 | 40.45 | 11569 |
| Miqos short | 36.7 | 35.5 | 1269 | 49.95 | 5142 |
| Ollama short | 96.1 | 34.9 | 1289 | 48.57 | 5345 |

The warm worker paid no additional dependency hashing or model load.
Do not compare cold startup using these sessions. The idle probe adds
deliberate waits. Peak temperatures were 67 °C Miqos and 65 °C Ollama.
Ollama telemetry included an implausible 590 W reading at startup.
Exclude it from power comparisons. No energy or efficiency conclusion.

Each idle window allowed one second to settle, then sampled ten summed
process-tree working sets about 200 ms apart, followed by one device-wide
NVIDIA used-memory query. Values below are median working set / device
reading in MiB. Miqos empty was before discovery, Ollama empty after
API readiness. Loaded samples followed the last request. Unloaded samples
followed worker exit or an empty Ollama model list.

| Process tree | Empty | Loaded idle | Unloaded |
|---|---:|---:|---:|
| Miqos probe | 60.7 / 0 | 1150.3 / 4597 | 85.5 / 0 |
| Controlled Ollama | 52.1 / 0 | 1217.0 / 4605 | 67.2 / 0 |

The resident worker and runtime account for most of Miqos's increase.
Process sums can double count shared pages. Device readings include
other workloads and can report zero on this laptop. They cannot prove
an exact per-process residual. After freeing context and model but before
worker exit, Miqos still saw 104 MiB local and 76 MiB shared. Teardown and
exit took 126 and 86 ms. The CLI releases the worker automatically on
completion or cancellation. No engine remains in the parent. Ollama's
keep_alive=0 returned in 30 ms, its list was empty at 148 ms and its
working set varied from 57 to 256 MiB during cleanup. Stopping the private
server after sampling took 111 ms. The harness confirmed exit.

Both unloaded probe measurements exceeded the 30 MiB core target.
This instrumented CLI process includes libraries and process overhead.
Isolated production core RAM, idle CPU, sustained unloaded VRAM,
GUI startup and installer size remain unmeasured.

## Evidence format and reproduction

Use [AGENTS.md](../../AGENTS.md) with a fresh `build/m6b2` configuration,
verified local SDK, both engine folders and optional Qwen and Stories
tests. Use Python 3.11+ on Windows. The current research runner expects
one NVIDIA GPU, the system nvidia-smi, known AC/battery state, and the
pinned model hash. The Ollama comparison uses the verified 6A manifest
and isolated model store. No calibration runs in the shipping CLI.
Use new output folders for new experiments. Example in PowerShell with
`$model` set to the local 009 Qwen blob, and no other inference engine
running.

```powershell
python -B benchmarks/calibrate.py --model $model --mode profile --out build/m6b2/new-profile
python -B benchmarks/calibrate.py --model $model --mode screen --limit 1 --out build/m6b2/new-screen
python -B benchmarks/calibrate.py --model $model --mode screen --out build/m6b2/new-screen
python -B benchmarks/calibrate.py --model build/stories15M-q4_0.gguf --mode cores --out build/m6b2/new-cores
python -B benchmarks/calibrate.py --model $model --mode resident --out build/m6b2/new-resident
python -B benchmarks/resident.py --idle --model $model --ollama (Get-Command ollama.exe).Source --out build/m6b2/new-ollama
python -B benchmarks/calibrate.py --model $model --mode cap --out build/m6b2/new-cap
```

For the original baseline use the 6B.1 runner and probe in its configured
`build/m6b` location. The intermediate profiles used the same runner with
PROBE pointed at the new Release build. No idle instrumentation in those
measurements. Preserve the local folders under `build/m6b2` listed in the
[handoff](../../HANDOFF.md). The pilot established 180 input tokens.
The first screen trial retained SHA-256
`f4d741c9ad5c0ea0275bdfe630c91d34a48238f010260607ddfa6775bf426dc5`
through a one-trial stop and resume.

- `protocol.json` binds model, workload, machine, driver, adapter identity,
  topology, power source, CPU limits, cases, backend, probe and scripts.
  `--limit` controls new work only. A changed protocol needs a new folder.
- `trials/` holds atomically saved successes and failures with raw logs.
  Resume checks the row and log hashes and reparses successful evidence.
  Interrupted sessions without a completed row restart in a new log.
  The first failure stops dispatch. Insufficient starting RAM defers a
  case without starting a worker. Power transitions and reported peaks
  at or above 80 °C invalidate the trial and stop subsequent work.
- `summary.json` schema 2 separates cases and exact observed min/max/final
  power limits, cache, placement and thermal band. Each request index has
  input/output counts, token digests, median and range for timings and
  rates. Peaks are integer bytes. Use protocol and row together. Unknown
  readings remain unknown. Neither the checksums nor stored measurements
  authorize execution. No automatic import, quality scoring or ranking.
- Release and Debug each passed 24/24 tests. The five Python policy tests
  cover invalidation, bounded search, adaptive exclusions, deferral and
  failure stop, and observed evidence. All 24 new Miqos schema 2 trial
  records passed offline revalidation. The 009 summary hash is unchanged.
