# Miqos handoff

6D.2B from 90e8af0. Preserve unrelated .gitignore and tests/budget_test.cpp,
all prior evidence, calibration history, packages and models. No unapproved downloads
or push. Stop before 6D.2C. Use build/m6d2b with both 6C.5 fixtures.
Preserve owner CONTINUATION.md and KV results. Candidate requested OLMoE
Q4_K_M. Verified b13361 tensor callback, CPU buffer and transfer exports.
Next configure and implement strict static worker, synthetic tests and suites.
No dynamic cache or automatic tuning.
Configured pinned SDK and added explicit placement constraints, OLMoE geometry and first-graph audit. Next build and test with synthetic GGUF.
Owner approved only OLMoE Q4_K_M, 7168 MiB RAM and 5632 MiB GPU incl. lower caps. Download to build/m6d2b and verify SHA-256 before use.
Synthetic live CPU OLMoE, CUDA 1/2 overridden OLMoE, 2/2 Qwen2 shared and conventional partial Qwen3 passed first-graph verification. OLMoE download interrupted at 618835586 bytes, resuming. Next targeted regression tests.
Release targeted tests passed 13/13. Next standalone runner and real OLMoE directory checks.
New standalone MoE runner persisted matched synthetic CUDA pair, resumed with only 01-layers. Added allocation log validation and explicit worker F16 confirmation. Next offline policy and configuration builds.
Recovery: HEAD 4d22277. Debug and Release CTest each completed 39/39. No active build, test, inference or download process. OLMoE .part has all 4213513024 bytes. Next verify published SHA-256, then run only uncompleted bounded trials under 7168 MiB RAM / 5632 MiB GPU, including 2048 and 3500 caps if feasible.
Verified the approved OLMoE SHA-256 and length. Directory passed inspection with 195 tensors. AC and live headroom permit starting bounded smoke tests. Existing synthetic trials retained.
OLMoE smoke validated all five CUDA placements at 5632/2048 MiB. Quality differs: full and 2048 answered 3719, other placements did not. Retain these results. Next 3500 MiB restricted case and CPU reference.
Seven real OLMoE cold trials sealed across olmoe-smoke019, olmoe-smoke3500 and olmoe-smokeCPU. Both restricted caps worked. All audited 195 tensors, generated 24 tokens and satisfied the resource guard. Quality parity failed against full GPU. Next finish docs and final checkpoint.
