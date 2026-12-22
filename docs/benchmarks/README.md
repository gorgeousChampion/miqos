# Miqos benchmark guide

Start with the [6F readiness assessment](../V1_CORE_READINESS.md),
the [frozen 025 plan](025-plan.md) and the [025 results](025-readiness.md).
They distinguish current measurements from earlier experiments. The
[project README](../../README.md) covers offline builds. Running tests
does not collect the extensive inference matrices.

## Reading the evidence

* Compare the same model digest, prompt formatting, token counts, sampling,
  context, precision, placement constraints and power state. Record actual
  placement, refusals, early stops and output differences. Matching text
  can still be incorrect.
* Cold means a new worker or process as specified in the report. File
  and driver caches may be warm. Resident probes reuse a loaded model.
  Their latencies do not describe a new CLI invocation.
* Worker first-token time can include load, context and prefill. Decode
  measures subsequent intervals. Process wall also includes parent work,
  optimization, verification and exit. Avoid summing overlapping phases.
* A sampled process tree can double count shared pages and miss short
  peaks. Private commit differs from working set. Device-wide GPU readings
  do not identify a single worker.
* Regret uses the best eligible observed manual configuration for the
  metric and workload. Small samples, changing power limits and overlapping
  ranges limit rankings. Compare quality and launch costs alongside rate.

## Experiment record

| Report | Question and scope |
|---|---|
| [001](001-cpu-ram-profiler.md) · [002](002-dxgi-profiler.md) | Initial CPU/RAM and DXGI profiler timings. Historical baselines |
| [003](003-memory-budgets.md) · [004](004-memory-review.md) | Live resource budgets and correctness review |
| [005](005-gguf.md) · [006](006-real-gguf.md) | Sparse synthetic GGUF inspection and independent real directories |
| [007](007-planning.md) | Offline planning and synthetic compatibility evidence |
| [008](008-execution.md) | Early guarded CPU and Vulkan execution |
| [009](009-competitive.md) · [010](010-integrity.md) | Historical direct and Ollama comparisons, failed placements and accounting corrections |
| [011](011-calibration.md) · [012](012-optimizer.md) | Capped execution, calibration and first optimizer smoke |
| [013 plan](013-plan.md) · [results](013-validation.md) | Originally independent. These prompts subsequently informed development |
| [014](014-adaptive.md) | Development comparison of workload and search-cost changes |
| [015 plan](015-plan.md) · [results](015-heldout.md) | Independent for that earlier revision. Cold, resident, direct CUDA/Vulkan and Ollama comparisons, with non-equivalent cases identified |
| [016](016-reliability.md) | Development diagnostics for GPU reuse and cost gates. Historical profile format |
| [017](017-kv.md) | KV storage, 4K execution and quality failures. Larger capacities are estimates |
| [018](018-moe.md) · [019](019-moe-execution.md) | Synthetic expert layouts and manual OLMoE placement |
| [020](020-moe-auto.md) | Experimental MoE search and numerical controls |
| [021 plan](021-plan.md) · [results](021-moe-validation.md) | Independent two-prompt MoE smoke. Same-placement agreement and response-quality failures |
| [022](022-memory.md) | Loading and transfer pairs, including mapping refusals |
| [023](023-backends.md) | Package discovery, fallback rules and first-use uncertainty |
| [024](024-profiles.md) | Protected profiles, model identity cost, optional telemetry and Vulkan residency |
| [025 plan](025-plan.md) · [results](025-readiness.md) | Frozen production 4152b8e. New CPU rounds and a single full GPU round. Extended GPU validation pending |

## Reproducing a study

Use the report's revision, exact fixtures, engine and command lines.
Historical reports may reference local evidence folders that are deliberately
excluded from Git. Some older protocols use different caps. Review and
authorize limits for your own machine before any live test. The normal
build will not acquire the required files. See [third-party notices](../../THIRD_PARTY_NOTICES.md).

The [025 standalone commands](025-readiness.md#reproduce-or-continue-in-powershell)
support bounded collection, resume and summary checks. Use a new label
on a fresh installation. Keep prior evidence and binaries intact. No
public checkout includes private manifests, protected profiles, raw
output logs or a populated run directory. Independent reproduction requires
collecting new evidence. Keep logs and sensitive data local.
