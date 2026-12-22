# Miqos handoff

Milestone 6D.4 complete from c37f21b. V1 scope remains frozen.
Preserve owner CONTINUATION.md, .gitignore and tests/budget_test.cpp
edits, existing models, calibration history and benchmark evidence.

Package catalog 829fa12, backend ranking 5be9b4a, guarded recovery
d64b970 and final eligibility and inventory 92414c5 passed verification.
Debug finalD2 and Release finalR each passed 48/48 in build/m6d4.
The earlier finalD failure is retained. The synthetic CPU and external
ranking fixtures now use equal evidence for timing comparisons.

Benchmark 023 records the three successful Stories trials and scoped
compatibility. Vulkan reported 1979 ms worker first-token latency
against an estimated 128-1024 ms. Optional NVML reached 31.21 MiB
median working set versus 9.61 MiB after Windows discovery. Preserve
the 023 logs. No test or benchmark reruns are needed for the docs.

Wait for authorization to begin 6E. The open 6E measurements include
NVML memory, startup and post-exit VRAM. Save the current commit and
evidence with the backend-complete recovery label.
