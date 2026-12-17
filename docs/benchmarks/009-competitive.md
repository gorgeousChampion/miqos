# Benchmark 009 — Competitive inference

Milestone 6A compares the existing Qwen2.5-Math-7B-Instruct Q4_K_M file
on the RTX 4060 Laptop GPU. Automated tuning and performance-based backend
selection remain outside this milestone. The original Milestone 5
measurements are preserved in `build/m5/inference.csv`.

## Method and reproduction

The pinned model SHA-256 is
`7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091`.
The runner checks the original file, isolates the Ollama model under
`build/m6a/ollama-models` and verifies that the manifest points to the
same blob. Ollama gets a private loopback server and cloud features
disabled for the trial. Default Ollama retains its automatic inference
settings. Controlled Ollama requests 4096 context, eight threads,
128-token batch, FP16 KV, greedy sampling and the intended layer count.
The server's logs and actual token counts establish which options took
effect. [Ollama generate API](https://docs.ollama.com/api/generate)
[Ollama create API](https://docs.ollama.com/api/create)

Direct llama.cpp uses the official b13361 server from each verified
archive and explicit device selection. The reference uses Miqos's Vulkan
worker with eight threads via the core reserve option. Miqos CUDA and
Vulkan choose placement and threads under the specified caps. Full uses
a 7000 MiB GPU cap and partial 3500 MiB, with 8192 MiB RAM authorization.
Direct full requests 29 offloaded layers (28 repeating blocks and the
output). Direct partial requests 21 with host KV. Ollama does not expose
the same KV placement control here. Compare the measured placements and
actual evaluated input tokens before treating two rows as controlled.
[llama.cpp server b13361](https://github.com/ggml-org/llama.cpp/blob/b13361/tools/server/README.md)

Each case uses a fresh local engine process. Direct server and Ollama
load once before the timed streaming request. The fresh servers prevent
prompt-cache hits. Direct also disables reuse explicitly. The OS file
cache and driver cache may remain warm. Miqos records worker load and
context setup separately. Its ready-to-first-token interval is calculated
from worker timings. Server time to first token includes the HTTP
interface. Application time includes verification, worker or server
startup, the request, teardown and runner overhead.

The runner uses fixed ASCII short and long prompts, 4096 requested
context where controlled, and up to 256 output tokens. It alternates
forward and reverse traversal across rounds. Round zero is a warm-up.
Five measured rounds are scheduled per case and prompt. Each atomic
JSON row records times, the actual input and output counts, power state,
offload evidence, and the raw log location. Error rows carry the reason.
Shorter outputs are retained, with summaries of full-length trials
reported separately. NVIDIA samples describe total device VRAM usage,
including other applications and display memory. Miqos also reports its
own DXGI process-local usage. Sampled process-tree working sets can
count shared pages twice and miss brief peaks.

```powershell
$ollama = (Get-Command ollama).Source
python -B benchmarks/competitive.py --model $model --ollama $ollama --out build/m6a/matrix
```

Resume with the same output directory, script, model, and executable
builds. Completed trial IDs are skipped, including recorded failures.
Interrupted attempts with only raw logs can be rerun and receive new raw
log filenames. Use a separate output folder for a changed protocol.
`--summary-only` reads completed JSON rows and writes a local summary.
The runner's lock serializes Miqos benchmark runs and checks for existing
inference processes before starting another case.

## Results

Measured on 17 December 2026 on Windows 11 build 26300, Core i9-14900HX
with 24 physical cores, and RTX 4060 Laptop GPU (8188 MiB) at PCI
`01:00.0`, NVIDIA driver 617.71. All 156 attempts started and ended on
AC. Ollama 0.40.21 used its bundled CUDA 13 runner. Miqos and direct use
llama.cpp b13361 with the pinned Vulkan or CUDA 12.4 package. Miqos CUDA
matched the selected Windows adapter to the installed backend's PCI
identity before inference.

Of 26 warm-up and 130 measured attempts, 144 generated all 256 tokens.
The other 12 were the Miqos CUDA partial arm, including its two warm-ups.
Every other arm ran five measured repetitions per prompt.

Values are medians except for the generation ranges, which show the
observed minimum and maximum. Load stage measures model load in Miqos
and model plus context initialization in the direct server. Ready
measures direct startup through model readiness or Ollama's empty preload
request. Ollama's preload omitted a separate load duration. First token
uses a resident model with fresh prompt state. Miqos measures inside the
worker. Server measurements include local HTTP. Application time includes
startup, verification and teardown. Peak RAM is sampled process-tree
working set. Device VRAM includes desktop use. The JSON summary contains
ranges and standard deviations for the other measured values.

| Prompt | Case | Full results | Load stage s | Ready s | First token s | Prompt tok/s | Generation tok/s [range] | Application s | Peak RAM MiB | Device VRAM MiB | Peak °C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | direct-cuda-full | 5/5 | 3.77 | 4.39 | 0.49 | 95.38 | 45.89 [44.75–47.58] | 10.63 | 1062.98 | 4577.00 | 71.00 |
| short | direct-cuda-partial | 5/5 | 4.70 | 5.20 | 0.41 | 117.99 | 14.60 [7.92–18.60] | 23.37 | 2164.35 | 3215.00 | 62.00 |
| short | direct-vulkan-full | 5/5 | 12.19 | 12.81 | 3.89 | 11.87 | 41.44 [38.75–47.96] | 22.70 | 1061.03 | 4473.00 | 68.00 |
| short | direct-vulkan-partial | 5/5 | 8.65 | 9.27 | 1.07 | 43.38 | 11.88 [6.16–14.83] | 32.29 | 1963.31 | 3130.00 | 62.00 |
| short | miqos-cuda-full | 5/5 | 3.89 | — | 0.35 | 132.06 | 46.85 [45.87–49.28] | 12.70 | 1079.49 | 4577.00 | 70.00 |
| short | miqos-cuda-partial | 0/5 | — | — | — | — | — | — | — | — | — |
| short | miqos-reference-full | 5/5 | 7.46 | — | 6.59 | 6.98 | 40.09 [36.90–42.60] | 22.01 | 907.78 | 4473.00 | 67.00 |
| short | miqos-reference-partial | 5/5 | 6.88 | — | 2.34 | 19.63 | 12.19 [6.85–17.20] | 30.83 | 1995.60 | 3130.00 | 62.00 |
| short | miqos-vulkan-full | 5/5 | 6.46 | — | 5.66 | 8.12 | 42.03 [34.13–47.49] | 20.11 | 1095.89 | 4473.00 | 69.00 |
| short | miqos-vulkan-partial | 5/5 | 6.90 | — | 2.51 | 18.34 | 9.94 [6.81–13.71] | 36.52 | 2004.75 | 3130.00 | 62.00 |
| short | ollama-controlled-full | 5/5 | — | 34.92 | 37.01 | 1.25 | 7.99 [6.75–15.35] | 118.80 | 1498.19 | 4583.00 | 65.00 |
| short | ollama-controlled-partial | 5/5 | — | 21.96 | 19.06 | 2.42 | 8.76 [5.63–10.77] | 78.34 | 2645.71 | 3437.00 | 64.00 |
| short | ollama-default | 5/5 | — | 44.14 | 27.65 | 2.68 | 35.90 [31.57–38.91] | 87.29 | 1170.43 | 4643.00 | 65.00 |
| long | direct-cuda-full | 5/5 | 3.68 | 4.66 | 1.49 | 1300.26 | 43.84 [41.63–46.84] | 12.57 | 1084.23 | 4601.00 | 71.00 |
| long | direct-cuda-partial | 5/5 | 3.92 | 4.40 | 17.66 | 109.42 | 9.12 [6.55–13.65] | 50.57 | 2176.36 | 3225.00 | 62.00 |
| long | direct-vulkan-full | 5/5 | 14.24 | 14.87 | 9.47 | 204.06 | 40.35 [39.45–45.26] | 31.02 | 1110.28 | 4503.00 | 68.00 |
| long | direct-vulkan-partial | 5/5 | 10.76 | 11.52 | 23.42 | 82.59 | 9.27 [5.45–12.38] | 62.94 | 2030.72 | 3317.00 | 62.00 |
| long | miqos-cuda-full | 5/5 | 4.84 | — | 1.51 | 1279.49 | 47.20 [46.47–47.90] | 13.87 | 1105.96 | 4599.00 | 71.00 |
| long | miqos-cuda-partial | 0/5 | — | — | — | — | — | — | — | — | — |
| long | miqos-reference-full | 5/5 | 7.96 | — | 12.92 | 149.47 | 38.95 [37.93–45.19] | 30.02 | 858.32 | 4501.00 | 68.00 |
| long | miqos-reference-partial | 5/5 | 7.46 | — | 29.61 | 65.24 | 6.04 [5.56–10.35] | 81.42 | 2085.91 | 3317.00 | 62.00 |
| long | miqos-vulkan-full | 5/5 | 7.54 | — | 12.93 | 149.38 | 40.16 [39.08–45.02] | 29.67 | 1064.82 | 4501.00 | 69.00 |
| long | miqos-vulkan-partial | 5/5 | 6.96 | — | 24.75 | 78.03 | 6.93 [5.21–9.69] | 71.35 | 2082.39 | 3313.00 | 62.00 |
| long | ollama-controlled-full | 5/5 | — | 30.16 | 23.02 | 83.95 | 13.34 [11.53–14.21] | 78.77 | 1521.61 | 4607.00 | 66.00 |
| long | ollama-controlled-partial | 5/5 | — | 19.89 | 24.96 | 77.46 | 8.63 [5.59–9.55] | 84.98 | 2671.56 | 3473.00 | 65.00 |
| long | ollama-default | 5/5 | — | 49.63 | 26.80 | 73.49 | 36.72 [32.19–38.02] | 94.11 | 1172.18 | 4651.00 | 66.00 |

## Matching and interpretation

- Successful controlled arms evaluated 46 short or 1931 long input tokens,
  then 256 output tokens with 4096 context. Direct and controlled Ollama
  used eight threads. Miqos selected 23 and its reference used eight.
  The full arms offloaded 29 of 29 layers including the output. Partial
  arms offloaded 21 layers. Direct and Miqos Vulkan partial kept KV in
  RAM. Ollama partial used its runner's own KV placement.
- Default Ollama evaluated 74 or 1959 input tokens after templating and
  also generated 256. Its logs showed 16 threads, a 512-token batch,
  4096 context, full offload, FP16 KV and automatically enabled Flash
  Attention. Controlled requests used 128-token batches, disabled Flash
  Attention and used greedy sampling. Keep the default row as an
  application baseline with different prompt and compute settings.
- At full offload, CUDA had lower time to first token and faster prompt
  evaluation than Vulkan in both b13361 frontends on this host.
  Miqos CUDA's median generation rate was higher than direct CUDA on
  both prompts, with overlapping ranges. Direct CUDA had lower median
  application latency on both prompts. Verification and worker setup
  contribute to Miqos's application time.
- With Vulkan partial offload, eight Miqos threads had faster median
  generation and application time on the short prompt. The ordering
  reversed on the long prompt. Direct CUDA partial had lower application
  latency than direct Vulkan partial. Direct Vulkan partial had slightly
  higher median long-prompt generation rate. The generation ranges overlap.
- Default Ollama generated faster than either controlled Ollama arm.
  Controlled partial generated faster than controlled full on the
  short prompt, while full led on the long prompt. Default Ollama's
  application time was lower than controlled full on the short prompt
  and higher on the long prompt. Batching, Flash Attention, threads and
  sampling changed together. The first prompt often took tens of seconds
  in Ollama even after the empty preload. The runners also use different
  builds and CUDA runtimes. The results establish the fresh-process gap
  on this host. The cause and long-lived server behavior remain unverified.
- Sampled GPU temperatures reached 72 °C. Six trial maxima contained
  isolated readings near 590 W, inconsistent with the other raw samples
  and the previous measured 55–80 W enforced limit. Those maxima are
  unreliable. The original raw samples and summaries are preserved.

## Artifacts and failure accounting

The final run stores raw logs and per-trial JSON under
`build/m6a/matrix/trials/`. Pilot evidence remains under
`build/m6a/smoke1/`, `smoke2/` and `smoke3/`. Pilot trials diagnosed
the removed b13361 `--no-mmap` flag, hard-link access restrictions and
Ollama's `manifests-v2` directory. The corrected pilots produced 256
tokens on direct Vulkan, direct CUDA, Miqos CUDA and controlled Ollama.
Pilot comparisons are exploratory. The first partial CUDA contrast also
exposed a budgeting difference. Direct llama.cpp logged a 1378.12 MiB
`CUDA_Host` model buffer at 21 offloaded layers with host FP16 KV. Miqos's
initial CUDA estimate inherited Vulkan's 64 MiB non-local staging
allowance. The Miqos guard stopped under the 3500 MiB combined GPU cap when
DXGI sampled about 1458 MiB non-local usage. Direct CUDA applies no such
combined cap, so its successful trial demonstrates placement capability
under a different memory constraint. All 12 Miqos CUDA partial attempts
stopped safely under that cap. CUDA partial planning remains experimental
until its accounting covers pinned host allocations.

The original run stopped between trials while an Ollama helper was
exiting. The resumed runner skipped the first 11 saved attempts and
introduced only a bounded between-trial teardown wait. Both protocol
hashes are recorded beside the trials. CUDA integration is at `9b5a810`.
The benchmark runner is at `225e965` and teardown recovery at `cca28f2`.

Re-running the completed matrix left all 156 trial hashes intact. The
generated `build/m6a/matrix/summary.json` has SHA-256
`c3ca48afc7331d09d4457afc15e6ef8ec36b0036d13ac44cbc0e4db01db34df4`.
Release and Debug each passed 22 regression checks after the matrix.
Logs are `build/m6a/verified-Release.log` and
`build/m6a/verified-Debug.log`. A separate 128-context Stories run
requested CUDA with the already verified Vulkan-only package and generated
eight CPU tokens under the permitted fallback path.
