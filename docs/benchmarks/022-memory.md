# 022 — Windows model loading and CUDA transfers

## Recommendation

Keep copy loading for a first run. Mapping helped one small CPU request.
Disabling pinned staging reduced sampled non-local graphics use in all
three GPU comparisons, with mixed latency and decode results. None of these
single pairs qualifies a new production default. Keep static MoE opt-in.
No lock authorization was requested or used in this experiment.

## What the worker can control

* The pinned [b13361 load modes](https://github.com/ggml-org/llama.cpp/blob/b13361/include/llama.h#L209-L224)
  apply to the inherited FILE* loader. Keep lazy mode off. Use NONE for
  copy and MMAP for a requested mapping. Avoid AUTO since [device capabilities](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1783-L1814)
  can change the result. Require a matching backend diagnostic. Both
  paths use the same restricted process, model handle, package checks
  and resource guards.
* [Windows mapping](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-mmap.cpp#L752-L812)
  covers the entire file. Prefetch can warm pages and fragment unmapping
  does nothing here. Check 32-byte data alignment, API and device support,
  then identify the committed read-only view by NT file path from the
  inherited handle and page-rounded size. Check disappearance after unload.
  MoE host tensors must also be in that view and pass the existing tensor
  audit. The CPU_Mapped buffer type differs from ordinary CPU storage.
* Keep both backend mlock modes disabled even when the export reports
  support. [Its retry](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-mmap.cpp#L903-L929)
  can call SetProcessWorkingSetSize. Manual mmap alone can accept an
  explicit whole-view lock allowance of 1–32 MiB. Limit the view to
  half the existing process minimum working set as well. Make one
  [VirtualLock](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtuallock)
  attempt only if eligible. Denial leaves the model unlocked with a
  reported error. Scope the lock to inference, check unlock before
  freeing the model and retain worker teardown on failure. No elevation,
  privilege adjustment, policy change or partial lock strategy.
* CUDA keeps [no_host for model weights](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model.cpp#L1317-L1348)
  after the [010 failures](010-integrity.md). CPU weights can thus stay
  pageable or file-backed. On copy loads the [upload path](https://github.com/ggml-org/llama.cpp/blob/b13361/src/llama-model-loader.cpp#L1617-L1699)
  can use four 1 MiB staging buffers when async, events, host buffers
  and device buffer type allow. A synchronous scratch path also exists.
  The pageable arm sets GGML_CUDA_NO_PINNED=1 only in the isolated
  child's environment and requires the host buffer capability to
  disappear. This affects the backend host allocator beyond initial
  weight upload. The [CUDA allocator](https://github.com/ggml-org/llama.cpp/blob/b13361/ggml/src/ggml-cuda/ggml-cuda.cu#L1750-L1760)
  can fall back to CPU storage. A CUDA_Host compute label alone cannot
  prove a successful pin. No independent API to choose staging batch size
  or schedule expert or KV transfers was used. Placement and KV remain
  fixed within pairs.

## Accounting and selection

Let H be the uncalibrated host copy requirement including CPU weights W,
runtime and cache. Let P be the host requirement after observed high-water
adjustment, F the GGUF file length, D local graphics and S non-local graphics.
For mapping use checked arithmetic for
`M = max(P, H - W + round_up(F, 65536))`. Copy and pageable use M = P.
Require M + S within available and authorized RAM after reserves, and
D + S within the graphics allowance. Separately screen P + D + S for
possible private commit including WDDM backing against the RAM cap and
available commit. A job limit and fresh worker checks still apply.

For example, H = P = 1024 MiB, W = 512 MiB, F = 4096 MiB, D = 3584 MiB
and S = 128 MiB require 1152 MiB host for copy or 4736 MiB for mmap,
3712 MiB graphics and a separate 4736 MiB commit envelope for either.
These constraints overlap. Never add them into one consumption figure.
A lock covers a subset of the charged view. Pinned pages can also
appear in process and WDDM counters. Never deduct assumed file-backed
or pinned savings to admit a candidate.

Instant retains copy without qualifying history. Quick and Deep can
challenge the leading eligible plan per backend and device with one
change at a time. Reuse existing placement, thread, batch, cache,
context and quality constraints. Restrict alternatives to supported
single-file, aligned b13361 CPU or discrete CUDA plans with ordinary
cache settings. Exclude capacity mode, resident workloads and explicit
copy. Give no assumed speed advantage for storage or cache warmth.
The existing calibration budget uses expected identical requests, launch
and generation costs, power state, lookup cost and observed noise.
Mode-specific history separates alternatives and preserves old copy keys.
Require three comparable observations on both sides with matching output
and a challenger upper cost below 95% of the incumbent lower cost.
MoE numerical checks and opt-in remain in force. A lost optional
capability before loading can permit one newly checked fallback to
the same plan's copy incumbent. Allocation failures, output, cancellation
and exhausted retry budgets preclude that fallback. See [execution](../execution.md).

## Release smoke results

Windows 11 build 26300, Core i9-14900HX, 15.73 GiB usable RAM, RTX 4060
Laptop GPU, AC. Sampled GPU maxima 49–55 °C. Release worker df85199,
runner dbeb681, b13361, 7168 MiB RAM and 5632 MiB combined GPU limits.
One independent worker per row, no warm-up. Model verification reads can
warm the filesystem. The cold part is the process. Filesystem cache state
was uncontrolled and no caches were cleared.

Use [017](017-kv.md) story and math prompts and [019](019-moe-execution.md)
retrieval. Eight threads, batch/microbatch 128/128, greedy 24 tokens,
F16 KV, Flash Attention off. Stories15M Q4_0 used CPU, 22 input tokens,
128 requested context. Qwen2.5-Math-7B-Instruct Q4_K_M used 28 GPU blocks
plus output, 23 input tokens. OLMoE Q4_K_M used 36 input tokens.
Layers means 8 GPU blocks plus output with the first 8 blocks on CPU.
Experts means 16 GPU blocks plus output with the first 8 blocks' routed
experts on CPU. GPU requests used 512 context. Each pair held placement fixed.

TTFT includes pre-load work through the first token. Completion adds
generation time. Outer includes probe startup, quality replay and teardown.
Rates are tokens/s. All timings are milliseconds.

| Model and mode | Load | TTFT | Prompt | Decode | Completion | Outer |
|---|---:|---:|---:|---:|---:|---:|
| Stories copy | 34.2 | 205.0 | 1624.9 | 1566.2 | 219.7 | 298 |
| Stories mmap | 22.1 | 150.5 | 1832.3 | 2998.5 | 158.2 | 223 |
| Qwen copy | 3383.7 | 6023.1 | 47.9 | 43.8 | 6548.0 | 7271 |
| Qwen pageable | 3818.3 | 6242.7 | 79.2 | 44.8 | 6756.4 | 7452 |
| Layers copy | 2837.8 | 5669.0 | 105.6 | 64.0 | 6028.4 | 6714 |
| Layers pageable | 2942.2 | 5739.0 | 105.5 | 65.0 | 6092.7 | 6744 |
| Experts copy | 3670.0 | 5669.1 | 82.5 | 88.5 | 5928.9 | 6506 |
| Experts pageable | 3510.5 | 5549.3 | 86.5 | 81.9 | 5830.1 | 6437 |

MiB rounded independently. Peak and steady mean columns give working set,
private commit, dedicated and shared GPU usage in that order. Unloaded
shows the last two counters after teardown inside the worker. Steady
means cover 2–18 samples. Fast peaks can be missed.

| Model and mode | Peak | Steady mean | Unloaded | Minimum available RAM | Process faults |
|---|---|---|---|---:|---:|
| Stories copy | 40 / 53 / 0 / 0 | 40 / 53 / 0 / 0 | 0 / 0 | 5350 | 11047 |
| Stories mmap | 35 / 35 / 0 / 0 | 35 / 35 / 0 / 0 | 0 / 0 | 5324 | 9874 |
| Qwen copy | 1027 / 5476 / 4348 / 86 | 1019 / 5465 / 4348 / 86 | 98 / 76 | 4356 | 342212 |
| Qwen pageable | 1017 / 5474 / 4348 / 76 | 1008 / 5462 / 4348 / 76 | 98 / 76 | 4318 | 466586 |
| Layers copy | 2844 / 5118 / 2198 / 98 | 2836 / 5111 / 2196 / 98 | 98 / 76 | 2486 | 800050 |
| Layers pageable | 2828 / 5116 / 2198 / 76 | 2821 / 5110 / 2196 / 76 | 98 / 76 | 2618 | 831895 |
| Experts copy | 2732 / 5114 / 2306 / 96 | 2724 / 5107 / 2304 / 96 | 100 / 76 | 2637 | 793096 |
| Experts pageable | 2718 / 5110 / 2306 / 76 | 2710 / 5103 / 2304 / 76 | 100 / 76 | 2657 | 815651 |

* Stories mapped 19,079,168 virtual bytes. After generation,
  [QueryWorkingSetEx](https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-queryworkingsetex)
  found 714 valid pages among 1024 sampled. The view disappeared on unload.
  This snapshot cannot establish sustained residency. A sub-16 ms decode
  interval makes the apparent speedup especially noisy.
* Qwen, Layers and Experts mmap failed the parent allowance check with
  5485, 5569 and 5389 MiB respectively free before margins. Keep those
  refusals. No large CUDA mmap performance was observed. A separate tiny
  synthetic CUDA G2/N1 mapping passed placement verification. Lock policy
  tests were synthetic only.
* All CUDA copy controls reported async upload. No pageable case did.
  Sampled peak shared usage fell by 10, 22 and 20 MiB respectively.
  Completion changed by +208, +64 and −99 ms, while decode changed by
  +2.2%, +1.6% and −7.5%. Retain ordinary CUDA staging by default.
  Fault counts combine soft and hard faults. Disk traffic, pin totals,
  achieved transfer bandwidth, overlap, post-process driver cleanup and
  effects on concurrent applications remain unknown.
* Matched prompt and generated IDs agreed in all four pairs. For 16
  teacher-forced suffix labels the reported perplexity deltas and
  256-bucket Jensen–Shannon divergences were zero. Suffix perplexities
  were 10.116, 34.373, 21.325 and 20.480 by pair. Bucket agreement cannot
  prove identical full logits. Both Qwen outputs missed the first-number
  target 821 and all OLMoE outputs failed the 019 retrieval criterion.
  Stories has no task score. No automatic promotion or quality claim.

## Recovery and standalone runs

The ignored `build/m6d3/runs/smoke022` holds the original probe, script,
manifests, logs, sidecars and sealed records. The Stories resume skipped
the completed copy. The original runner stopped on a negative result.
After review the same guarded launch function ran only outstanding
independent cases. All eleven original records retained their status
(eight successes and three failures). Rechecked hashes offline. Revision
494236f records only the specific parent whole-view refusal as declined
and continues. Other failures still stop. Debug and Release passed 47/47
each, including mapped CPU teardown, invalid modes, resource pressure,
supervisor recovery and benchmark integrity. Logs are under
`build/m6d3/guard{D,R}-test.log`.

From the repository in PowerShell, use the Release build in build/m6d3,
Python 3.11+ and the existing local files. Run each suite independently.
OLMoE adds a CPU pair to the two GPU placements. Even rounds reverse
mode order. No suite enables locking.

```powershell
$qwen = (Select-String -Path .\build\m6d3\CMakeCache.txt -Pattern '^MIQOS_QWEN:FILEPATH=').Line.Split('=')[1]
.\scripts\benchmark.ps1 -Suite memory-stories -Run standalone022 -Rounds 3 -RamMiB 7168 -Model .\build\stories15M-q4_0.gguf
.\scripts\benchmark.ps1 -Suite memory-qwen -Run standalone022 -Rounds 3 -RamMiB 7168 -GpuMiB 5632 -Model $qwen
.\scripts\benchmark.ps1 -Suite memory-olmoe -Run standalone022 -Rounds 3 -RamMiB 7168 -GpuMiB 5632 -Model .\build\m6d2b\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf
.\scripts\benchmark.ps1 -Suite memory-olmoe -Run standalone022 -Summary
```

Use `-MaxNew 1` for a bounded step. Ctrl+C interrupts. Repeat the same
command to resume completed evidence, including declines. Change the
suite name for other summaries. Inspect summary.json and individual
records in the suite folder. Review retained failures before starting
a fresh label. Use a new label for changed binaries, settings or scripts.
Never relabel a refusal as a measured run.
