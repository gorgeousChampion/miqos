# Miqos handoff

6D.2A from 393d563. Preserve unrelated .gitignore and tests/budget_test.cpp,
all prior evidence, calibration history, packages and models. No downloads
or push. Stop before 6D.2B. Use build/m6d2a with both 6C.5 fixtures.
Preserve CONTINUATION.md and all 25 KV rows. 6D.1 evidence in docs/benchmarks/017-kv.md.
Verified local b13361 headers, exports and hashes against cmake/llama.cmake.
Static CPU expert overrides are possible, experimental expert caching stays off.
Next configure, add shard and MoE inspection, static planning and tests. No MoE execution.
Ordered shard and MoE directory implementation plus synthetic fixtures ready. Next build and test Release.
Release built. GGUF and MoE synthetic tests 6/6 passed. Next static placement, traffic model and hardware scenarios.
Added shared branch profile, static CPU override descriptions, resident/active costs and ranking heuristics. Next build and exercise synthetic placements.
Corrected GpuKind namespace from first placement build. Zero-cap hardware snapshot recorded in build/m6d2a/host-live.txt. Next rerun Release.
Release planning, optimizer and MoE tests passed 10/10. Next large synthetic feasibility, split end-to-end and full Debug/Release runs.
Added payload-free full-scale synthetic directories and end-to-end shard planning tests. Next verify scenario outputs and builds.
Full-scale synthetic probes and shard CLI passed 4/4. Added host KV transfer term, worker commit warning, stricter regression checks. Next full builds and CTest.
Release 30/30 passed. Debug built without warnings. Both ggml-base.dll files export ggml_backend_cpu_buffer_type. Next Debug CTest and docs.
Debug 30/30 passed including synthetic full-scale 27 scenarios and shard CLI. Next finalize docs and evidence.
