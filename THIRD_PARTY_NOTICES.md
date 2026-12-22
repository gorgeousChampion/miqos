# Third-party components and distribution boundaries

This inventory covers the pre-alpha **source tree**. Miqos contains
application code, small API declarations, hash manifests, test fixture
generators, synthetic prompts and benchmark reports. The reviewed tree
contains no engine archive, model weights, vendor SDK header, packaged
runtime or third-party testing framework. This file records provenance
and review tasks. The [MIT License](LICENSE) applies to Miqos-owned source
code. Third-party components and models retain their own terms and notices.

## Build and runtime

| Component | Use and provenance | Distribution considerations |
|---|---|---|
| Windows SDK, MSVC and Windows system APIs | The C++20 build uses Windows declarations and system services including DXGI, DXCore, GDI32, PowrProf, BCrypt and Crypt32. | Users supply the toolchain and OS. Review the [Visual Studio 2022 redistribution list](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) and applicable SDK terms before packaging any runtime. Keep OS and driver DLLs out of the package. |
| llama.cpp and GGML | [b13361](https://github.com/ggml-org/llama.cpp/releases/tag/b13361), [MIT license](https://github.com/ggml-org/llama.cpp/blob/b13361/LICENSE), Copyright (c) 2023-2026 The ggml authors. See also [GGML](https://github.com/ggml-org/ggml/blob/master/LICENSE). | Keep the complete applicable copyright and MIT permission notice with copies or substantial portions. Use the notices accompanying the exact build, including additional upstream components. |
| LLVM OpenMP | Both reviewed llama.cpp Windows engine archives contain `libomp.dll` and `LICENSE-LLVM-OpenMP`. [Apache-2.0 with LLVM exceptions](https://llvm.org/LICENSE.txt). | The acquisition script extracts selected DLLs and leaves that license in the archive. Retain it with any redistribution and review the exceptions and any additional notices. |
| NVIDIA CUDA | Optional b13361 CUDA 12.4 backend, `ggml-cuda.dll`, `cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll`. | [CUDA 12.4.1 agreement](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html), distribution requirements and Attachment A. Runtime and cuBLAS entries have conditions including application integration, access and downstream terms. Confirm the actual component versions, accompanying notices and grants before bundling. No NVIDIA driver redistribution planned. |
| NVIDIA Management Library | `src/nvml_detail.hpp` contains a small Windows ABI subset. `src/gpu_nvml.cpp` queries the installed driver. See [NVML API](https://docs.nvidia.com/deploy/nvml-api/index.html) and [NVIDIA header notice](https://github.com/NVIDIA/go-nvml/blob/main/pkg/nvml/nvml.h). | No SDK or import library required. NVIDIA retains rights in its headers. The separate 12.4.127 reference header carries Copyright 1993-2023 NVIDIA Corporation. All rights reserved. Keep that file outside Git. Review declaration provenance and retain original notices if importing vendor code. |
| Vulkan | `src/vulkan_probe.cpp` describes the limited Windows x64 Vulkan 1.2 ABI used for device queries. The optional engine supplies `ggml-vulkan.dll`. The system supplies the loader. | [Khronos headers](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) have file-specific terms, including Apache-2.0 and MIT. [Vulkan Loader](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/LICENSE.txt) has its own notices. Review exact files before importing headers or shipping a loader. |

[Acquisition](scripts/fetch-llama.ps1) is an explicit user action. It
verifies selected files against the [base manifest](cmake/llama-b13361.sha256)
and [CUDA manifest](cmake/cuda-b13361.sha256). The local SDK comprises
`llama.h`, `gguf.h`, `ggml.h` and the GGML alloc, backend, CPU and opt
headers. Shared DLLs include `llama`, `ggml`, `ggml-base` and
`ggml-cpu-haswell`. CMake copies verified headers to the build directory.
A hash identifies a file. It conveys no redistribution rights.

## Models and experiments

| Local fixture or tool | Provenance and scope |
|---|---|
| Stories15M Q4_0 | [ggml-org file](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q4_0.gguf). The GGUF lacks a license label. A digest-specific test exception allows completion. Do not redistribute or infer model rights from llama.cpp licensing. Resolve provenance and terms separately. |
| Qwen2.5-Math-7B-Instruct Q4_K_M | [Qwen model](https://huggingface.co/Qwen/Qwen2.5-Math-7B-Instruct) and [Bartowski conversion](https://huggingface.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF) declare Apache-2.0. |
| OLMoE-1B-7B-0924-Instruct Q4_K_M | [AllenAI model](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct) and [Bartowski conversion](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF) declare Apache-2.0. |
| Ollama and direct llama.cpp | Separately installed historical benchmark subjects. [Ollama MIT license](https://github.com/ollama/ollama/blob/main/LICENSE), Copyright (c) Ollama. Check the exact version and bundled components independently. Strata appears in recommendation policy and synthetic tests only. |

For any future Apache-2.0 redistribution check [section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
Supply the license, retain applicable notices and attribution, identify
modified files and carry required NOTICE material where present. Verify
the precise model revision, tokenizer, quantization and provenance before
acquisition or distribution. Other models mentioned in research reports
are candidates only. A parsed license string alone cannot settle rights.

CMake/CTest, PowerShell, Python standard-library scripts and Git are
development tools supplied by the developer. CTest uses project-written
C++ and Python fixtures. CI calls [actions/checkout](https://github.com/actions/checkout/blob/v7.0.1/LICENSE)
at a pinned version. No action code is vendored. This inventory covers
observed files and direct dependencies. Before publishing a binary,
review its complete dependency set, notices, upstream modifications and
permissions separately.
