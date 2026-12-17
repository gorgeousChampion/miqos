# Miqos handoff

6B.2, 17 December 2026. Stop before 6C. Starting HEAD 9a1a12c,
runtime 09a2db8. Preserve the unrelated .gitignore change, build/m6a,
build/m6b and all build/m6b2 evidence. Read DECISIONS.md and benchmark
010. No downloads or system changes.

Release and Debug 24/24 each. Keep verified-*-last.log and the
earlier runtime-last.log. New evidence under build/m6b2 includes baseline,
hash, identity, overlap and nvml (3 runs each), pilot.log, screen (9 GPU
successes, unchanged first trial after resume, four CPU cases deferred),
cores (12 pinned Stories fixture successes), ollama-idle and miqos-idle
(3 requests each), cap-deferred.json and cap (two successful 3500 MiB
runs at 5327/5479 MiB free, 16/29 CUDA, host KV, 46 in, 256 out).
All 18 screen requests matched token IDs. Long-form cap wording changed
versus full offload but both gave 5050.

All 24 Miqos trial records revalidated against logs, probe and scripts.
No benchmark engines running. Next write benchmark 011, update ROADMAP
and docs, then prepare final handoff.
