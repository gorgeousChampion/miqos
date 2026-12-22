# Working on Miqos

The current priority is a reliable Windows application for non-technical
users. Review the [specification](SPECIFICATION.md), [roadmap](ROADMAP.md)
and [engineering decisions](DECISIONS.md). The V1 scope is frozen.
Keep research proposals in the [backlog](RESEARCH_BACKLOG.md).

Miqos-owned source code is available under the [MIT License](LICENSE).
Discuss a proposed change before contributing code or third-party material.
Review the [third-party notices](THIRD_PARTY_NOTICES.md) before including
external code. Development uses
AI-assisted coding and review. Contributors remain responsible for
checking correctness, provenance and test evidence.

## Reproducing an issue

1. Use the [offline build and test instructions](README.md#build-on-windows).
   Record the revision, configuration, OS, compiler, SDK and relevant
   hardware class. A small synthetic fixture is preferable to real weights.
2. Describe the smallest reproducible input, authorized memory limits,
   expected result and actual result. State whether the failure occurs
   before or after worker launch. Follow [SECURITY.md](SECURITY.md) for
   suspected vulnerabilities.
3. Keep credentials, user paths, personal prompts, machine IDs and raw
   logs private. Inspect the staged diff before sharing anything.

## Changing code

Use C++20, MSVC /W4 and checked byte arithmetic. Keep collection, policy
and presentation separate. Preserve CPU operation on optional provider
failure, explicit resource authorization, context and quality constraints,
fresh checks, bounded cancellation and dependency verification. Follow
[AGENTS.md](AGENTS.md) for the local checkpoint workflow.

Run affected tests in Release and Debug, including refusals and cleanup.
For timing changes use Release and the [benchmark methodology](docs/benchmarks/README.md).
Report uncertainty, failed trials and missing hardware coverage. A new
hardware or model claim needs evidence. Avoid adding model weights,
downloaded engines, generated projects, protected profiles or raw logs.
