# Miqos handoff

6D.2B complete from 90e8af0. Stop before 6D.2C. Preserve owner
CONTINUATION.md, .gitignore and tests/budget_test.cpp changes, all
prior benchmark and calibration evidence, packages and models.

4d22277 implemented opt-in CPU and CUDA execution, synthetic worker
tests and the first-graph audit of persistent weight buffers.
bd1b4b3 added FP16 confirmation and the standalone resumable runner.
Release and Debug both passed 39/39 in build/m6d2b. Keep the copied
release-cte-full.log and debug-cte-full.log.

Approved OLMoE Q4_K_M only. Resumed transfer verified 4213513024 bytes
and upstream SHA-256 (build/m6d2b/olmoe-verified.txt). Seven cold
Release trials under 7168 RAM / at most 5632 GPU MiB audited all 195
weights and generated 24 tokens. Restricted GPU caps of 2048 and
3500 MiB worked. Exact full GPU at 2048 refused before loading.
The full GPU and 2048 trials returned 3719. Other arms failed that
retrieval check. Numerical parity is unverified. Keep MoE opt-in.
No dynamic expert cache, auto tuning or split-model execution.

See docs/benchmarks/019-moe-execution.md for measurements, exact
standalone commands and run labels. Raw sealed rows and logs remain
under build/m6d2b/runs/olmoe-smoke*. Do not repeat completed valid
trials. Next action is owner review. No pending operation. No push.
