# Miqos handoff

6D.1 from 7edc0e0. Preserve unrelated .gitignore and tests/budget_test.cpp,
all prior evidence, calibration history, packages and models. No downloads
or push. Stop before 6D.2. Use build/m6d1 with both 6C.5 fixtures.
6D.1 verified and documented in docs/kv-cache.md and
docs/benchmarks/017-kv.md. fb5c428 added planning and verified pairs.
6ab2cc0 added diagnostics and excluded Q4 keys. c968e09 added prompt
files. Debug and Release CTest 26/26 each, offline Release targeted
3/3, Python 19/19. Qwen auto Q8/Q4 read a verified 11135-byte UTF-8
prompt with 2700 input and 24 output tokens at 4096 under 6700 MiB
RAM / 5310 MiB GPU. All 25 prior pilot rows and logs verified intact.
Optional NVML idle measured 31.23 MiB. Above-4K runtime, broader quality,
matched-power speedup and TurboQuant integration remain unvalidated.
Next action is owner review of 6D.1. No pending run. Stop before 6D.2.
Preserve owner CONTINUATION.md, .gitignore and tests/budget_test.cpp.
