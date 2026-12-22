# Miqos handoff

6E from f946a4c. Preserve V1 freeze, .gitignore, tests/budget_test.cpp,
CONTINUATION.md, archived runs, previous builds, models and calibration.
Use build/m6e. Approved Stories, Qwen and OLMoE only, 7168/5632 MiB
RAM/GPU ceilings. No push. Stop before 6F.

6E complete. 9ac32f5 isolated optional NVML, 04c9fc5 protected v4 profiles
and verification diagnostics, 8836f50 standalone 024. See docs/optimizer.md
and docs/benchmarks/024-profiles.md for CLI, security and timing boundaries.
Release 49/49 (14.70 s), Debug 49/49 (12.42 s) with current-user DPAPI.
Both built in build/m6e. Pilot024 all 15 exit 0, summary verified. Review
without new launches via .\scripts\benchmark.ps1 -Suite profiles -Run pilot024 -Summary.
Preserve the original binaries and isolated pilot store. No reruns needed.

Stories restored 13 samples in 5.58 ms. No measured promotion. Explicit
Qwen identity check on a miss spent 3625 ms hashing. Passive 9.68 MiB,
post-NVML 9.95 MiB, temporary combined 38.18 MiB. Live Windows discovery
can exceed 1 s. Cold Vulkan first token remains uncertain. No physical
reboot, long idle I/O trace or cross-machine validation. Legacy v3
remains separate. Next action is to await explicit authorization for 6F.
