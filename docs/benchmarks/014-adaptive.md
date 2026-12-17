# 014 · Workload-aware development checks

17 December 2026, Release b493a1b, Windows 11 build 26300, VS 2022 x64,
i9-14900HX (8P/16E, 32 logical), 15.73 GiB RAM, RTX 4060 Laptop,
driver 617.71, AC. Same machine, verified b13361 builds, fixture digests,
raw prompts, context, greedy sampling and caps as [013](013-validation.md).
The workloads informed development. These results cannot independently
validate the new policy. Reserve fresh evaluation for 6C.4.

## Matched one-off deliveries

Reused 013's saved automatic runs for the before column. After uses the
same order within the three automatic modes, excluding old manual and
history arms. Three new launches per cell, no discarded warm-up. Every
process started a new worker. File cache and power were uncontrolled.
Each rate excludes the first output token. Wall time includes all phases
through supervisor exit. Search includes history and private trials.
Numbers are medians. Brackets give the new observed range.

| Workload | Mode | Decode tok/s before → after | Wall ms before → after | Search ms before → after |
|---|---|---:|---:|---:|
| Stories short | Instant | 819 → 2540 [2404–3813] | 136 → 147 [139–148] | 0.09 → 0.13 |
| | Quick | 3632 → 3311 [2337–3408] | 817 → 138 [138–142] | 687 → 0.15 |
| | Deep | 3751 → 2401 [2033–2617] | 1206 → 140 [140–154] | 1069 → 0.15 |
| Stories long | Instant | 850 → 2949 [1860–3091] | 137 → 143 [127–163] | 0.08 → 0.09 |
| | Quick | 2798 → 2869 [2046–3878] | 868 → 143 [139–168] | 725 → 0.13 |
| | Deep | 3683 → 3200 [2956–3346] | 1509 → 136 [132–143] | 1376 → 0.15 |
| Qwen short | Instant | 39.97 → 46.42 [44.40–46.42] | 7073 → 6697 [5468–7306] | 0.41 → 0.53 |
| | Quick | 40.77 → 45.13 [44.57–46.91] | 15177 → 5560 [5533–5695] | 8899 → 0.61 |
| | Deep | 40.98 → 45.82 [44.36–46.56] | 15089 → 5497 [5495–5671] | 9164 → 0.61 |

All 27 one-off runs skipped new trials. Within a workload they delivered
the same configuration. Differences between the new modes therefore
reflect run-to-run variability. Instant Stories decode improved, yet
median wall time increased on both shapes. Short replies contain only
15 decode intervals. Short Quick and both Deep Stories decode medians
fell relative to the prior measured search. Avoiding calibration saved
considerable time overall. Long Instant ranges overlap the prior run.

The old Stories estimate kept scaling with thread count. It picked 23
threads while Quick sometimes explored only batches around that choice.
The new bandwidth and synchronization model chose the fast physical
core count (eight here) for both 10- and 67-token prompts. Long Quick
now includes eight, 23 and four threads before the two batch variants.
New Instant median load / worker first / prefill were 17.7 ms / 28.1 ms /
1132 tok/s short and 17.9 ms / 30.9 ms / 6007 tok/s long.

All Qwen deliveries used 23 host threads, CUDA, 28 blocks plus output,
128/128, device FP16 KV and flash off. Of 453 settings, 148–203 were
excluded across the ten runs and 53 retained. The CUDA and Vulkan
balanced priors were very close (both displayed as 1 after rounding).
The model traded higher package startup against lower transfer and
first-shape cost. This is a high-uncertainty decision. Instant median
load / worker first / prefill were 3073 ms / 3263 ms / 182 tok/s.
The previous 013 manual eight-thread CUDA reference reached 48.54 tok/s
and 4280 ms median wall. The new choice still trails that earlier
reference. Changes to both thread count and backend, different session
conditions and variable power preclude a causal backend comparison.

## Explicit repetition and uncertainty

Each following case ran once. Horizons are forecasts of future identical
work. The harness did not generate thousands of requests.

- Stories long, generation, 4096 expected requests. Quick tried three
  configurations in seven trials and spent 710 ms. The four-thread
  median decode time for 15 intervals was 4.737 ms versus 5.885 ms
  with eight. It switched to four threads and delivered 3350 tok/s.
  Worker total ranges (86.68–89.18 versus 90.89–103.33 ms) missed the
  required 5% separation. No reliable request break-even.
- Deep started with separate empty history, tried seven configurations
  in 13 trials and spent 1364 ms. Spread was high. It kept the eight-thread
  incumbent and delivered 2619 tok/s. The following Instant read all
  13 protected samples in 4.58 ms of search, ran zero trials and delivered
  2607 tok/s. The two histories remained separate.
- Qwen short, balanced, 100 expected requests, 45 s Deep budget.
  CUDA's limit varied from 71.688 to 80 W at 63 °C. It was rejected.
  Vulkan then ran at a reported 80 W, 64 °C, 9996 ms worker total.
  The revised cost of finishing the comparison exceeded remaining time.
  The scheduler stopped without retry, after 22.566 s of search. It kept
  CUDA, delivering 40.26 tok/s in 30.976 s wall. Sampling the other
  backend succeeded. A reliable comparison and cost recovery did not.
  This is an expensive remaining weakness under dynamic power.

Across all 31 deliveries the effective token counts and output text
SHA-256 matched the 013 manual anchors. No failures or fallbacks.
Peak worker working set / private commit was 41.1 / 52.7 MiB for
Stories and 1021 / 5701 MiB for Qwen. Qwen peak local / shared was
4576 / 88 MiB. Qwen delivery limits spanned 55–80 W, observed peak draw
62.4–79.0 W, peak temperature 56–63 °C. No hardware settings changed.
The live measurements cover cold execution only. Resident projections
and generalization to other systems remain unverified.

## Reproduction and checks

From the checkout with 013 artifacts and fixtures present, use the
[Windows build environment](../../AGENTS.md) and the 012 configuration
with `build/m6c3` as the build directory. Use a normal Windows account
with DPAPI. The benchmark CLI SHA-256 was
`fdd67fbab12ed9bcc9ce4b096054aac547ff014c113993a794a3f65c50dc20e6`.

```powershell
python -B benchmarks/adaptive.py cpu
python -B benchmarks/adaptive.py gpu
python -B benchmarks/adaptive.py cpu --analyze
python -B benchmarks/adaptive.py gpu --analyze
python -B benchmarks/test_validation.py
```

The first two commands resume the matching protocol under
`build/m6c3/development`. Use a fresh `--label` for a different build.
The last three need no inference. Each completed run has separate JSON,
raw output, memory samples and integrity metadata. The CLI persists
accepted samples individually. The harness uses the 013 lock, RAM
screens, saved reference data and model identities. No benchmark record
is imported into the optimizer.

Release 26/26 in 11.59 s, Debug 26/26 in 10.62 s. See
`release2-last.log` and `debug1-last.log` in `build/m6c3`. Seven offline
validation tests also passed. Policy tests cover asymmetric cores,
missing telemetry, memory changes, alternative backend scheduling,
bounded retries, insufficient budgets, historical recovery, incompatible
ranges, prefill objectives and cold versus resident cost. No independent
regret or product-wide performance claim follows from this check.
