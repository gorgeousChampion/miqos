cmake_minimum_required(VERSION 3.20)

project(miqos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4)
endif()

add_library(miqos_core STATIC
    src/budget.cpp
    src/gguf.cpp
    src/backends.cpp
    src/packages.cpp
    src/placement.cpp
    src/recommend.cpp
    src/optimizer.cpp
    src/explain.cpp
    src/vulkan_probe.cpp
    src/hardware.cpp
    src/gpu_dxgi.cpp
    src/gpu_nvml.cpp
)
target_include_directories(miqos_core PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(miqos_core PRIVATE dxgi dxcore gdi32 powrprof)

include(cmake/llama.cmake)
add_executable(miqos src/main.cpp src/inspect_cli.cpp)
target_link_libraries(miqos PRIVATE miqos_execution)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 3.11 QUIET COMPONENTS Interpreter)
    if(WIN32 AND Python3_Interpreter_FOUND)
        add_test(NAME loading.runner COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_trials_test.py")
        add_test(NAME moe.runner COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_runner_test.py")
        add_test(NAME moe.heldout COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_heldout_test.py")
        add_test(NAME calibration.policy COMMAND "${Python3_EXECUTABLE}" -B
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/calibration_test.py")
    endif()
    add_test(NAME backend.inventory COMMAND miqos engines)
    set_tests_properties(backend.inventory PROPERTIES PASS_REGULAR_EXPRESSION "File checks only"
                        FAIL_REGULAR_EXPRESSION "Verifying engine|generation_tok_s=")
    add_executable(execution_test tests/execution_test.cpp)
    target_include_directories(execution_test PRIVATE src)
    target_link_libraries(execution_test PRIVATE miqos_execution)
    add_test(NAME execution.isolation COMMAND execution_test)
    set_tests_properties(execution.isolation PROPERTIES TIMEOUT 20)
    add_test(NAME execution.invalid COMMAND miqos run --tokens 0 --engine-dir here --prompt test test.gguf)
    set_tests_properties(execution.invalid PROPERTIES WILL_FAIL TRUE)
    # Real integration tests are opt-in and never download assets.
    set(MIQOS_STORIES "" CACHE FILEPATH "Local pinned Stories GGUF for CPU integration tests")
    if(MIQOS_LLAMA AND EXISTS "${MIQOS_LLAMA_DIR}/sdk")
        target_compile_definitions(execution_test PRIVATE MIQOS_TEST_HISTORY)
        add_executable(profile_store_test tests/profile_store_test.cpp)
        target_include_directories(profile_store_test PRIVATE src)
        target_link_libraries(profile_store_test PRIVATE miqos_execution)
        add_test(NAME profiles.store COMMAND ${CMAKE_COMMAND}
            -DFIXTURE=$<TARGET_FILE:profile_store_test> -DCLI=$<TARGET_FILE:miqos>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/profile_store.cmake")
        if(Python3_Interpreter_FOUND)
            foreach(family olmoe llama qwen2moe qwen3moe)
                set(fixture "synthetic-${family}-$<CONFIG>.gguf")
                add_test(NAME moe.fixture.${family} COMMAND "${Python3_EXECUTABLE}" -B
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_fixture.py" "${fixture}" ${family})
                set_tests_properties(moe.fixture.${family} PROPERTIES FIXTURES_SETUP tiny_${family})
                add_test(NAME moe.worker.${family} COMMAND miqos run --moe-static --backend cpu
                    --engine-dir "${MIQOS_LLAMA_DIR}" --ram-mib 1536 --context 128 --tokens 8
                    --prompt "Once upon a time" "${fixture}")
                if(family STREQUAL "olmoe")
                    add_test(NAME loading.mapped COMMAND miqos run --moe-static --backend cpu
                        --memory mmap --engine-dir "${MIQOS_LLAMA_DIR}" --ram-mib 1536 --context 128
                        --tokens 8 --prompt "Once upon a time" "${fixture}")
                    set_tests_properties(loading.mapped PROPERTIES FIXTURES_REQUIRED tiny_olmoe
                        PASS_REGULAR_EXPRESSION "view_bytes=[1-9][0-9]* lock_requested=0 locked_bytes=0 .*released=1" TIMEOUT 45)
                    add_test(NAME loading.reject COMMAND miqos run --moe-static --backend cpu
                        --memory pageable --ram-mib 1536 --prompt "Hello" "${fixture}")
                    set_tests_properties(loading.reject PROPERTIES FIXTURES_REQUIRED tiny_olmoe WILL_FAIL TRUE)
                endif()
                add_test(NAME moe.auto.${family} COMMAND miqos run --moe-auto --no-history
                    --engine-dir "${MIQOS_LLAMA_DIR}" --ram-mib 1536 --context 128 --tokens 8
                    --prompt "Once upon a time" "${fixture}")
                set_tests_properties(moe.auto.${family} PROPERTIES FIXTURES_REQUIRED tiny_${family}
                    PASS_REGULAR_EXPRESSION "routed_cpu=6 routed_gpu=0" TIMEOUT 45)
                set_tests_properties(moe.worker.${family} PROPERTIES FIXTURES_REQUIRED tiny_${family}
                    PASS_REGULAR_EXPRESSION "routed_cpu=6 routed_gpu=0" TIMEOUT 45)
            endforeach()
        endif()
        # Compile a separate instrumented executable. Probe options and
        # resident request handling never enter the production binary.
        add_executable(calibration_probe benchmarks/probe.hpp src/main.cpp src/inspect_cli.cpp
                       src/execution.cpp src/llama_adapter.cpp src/tuning.cpp src/history.cpp)
        target_compile_definitions(calibration_probe PRIVATE MIQOS_HAS_LLAMA MIQOS_PROBE)
        # Independent validation uses regular optimizer settings and the
        # same pinned runtime. No diagnostics are compiled into miqos.
        add_executable(moe_holdout benchmarks/holdout.hpp src/main.cpp src/inspect_cli.cpp
                       src/execution.cpp src/llama_adapter.cpp src/tuning.cpp src/history.cpp)
        target_compile_definitions(moe_holdout PRIVATE MIQOS_HAS_LLAMA MIQOS_HOLDOUT)
        target_include_directories(moe_holdout PRIVATE benchmarks "${CMAKE_CURRENT_BINARY_DIR}")
        target_include_directories(moe_holdout SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/llama-sdk")
        target_link_libraries(moe_holdout PRIVATE miqos_core bcrypt crypt32)
        add_executable(idle_benchmark benchmarks/idle.cpp)
        target_link_libraries(idle_benchmark PRIVATE miqos_execution)
        target_include_directories(calibration_probe PRIVATE benchmarks "${CMAKE_CURRENT_BINARY_DIR}")
        target_include_directories(calibration_probe SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/llama-sdk")
        target_link_libraries(calibration_probe PRIVATE miqos_core bcrypt crypt32)
        add_executable(transfer_benchmark benchmarks/transfers.cpp)
        target_include_directories(transfer_benchmark PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}")
        target_include_directories(transfer_benchmark SYSTEM PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/llama-sdk")
        target_link_libraries(transfer_benchmark PRIVATE miqos_execution)
    endif()
    if(MIQOS_STORIES AND MIQOS_LLAMA AND EXISTS "${MIQOS_LLAMA_DIR}/sdk")
        add_test(NAME execution.stories COMMAND miqos run --engine-dir "${MIQOS_LLAMA_DIR}"
            --task completion --ram-mib 1536 --context 128 --tokens 8 --prompt "Once upon a time" "${MIQOS_STORIES}")
        set_tests_properties(execution.stories PROPERTIES PASS_REGULAR_EXPRESSION "output=8 " TIMEOUT 45)
        add_test(NAME execution.rejections COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:miqos>
            "-DENGINE=${MIQOS_LLAMA_DIR}" "-DSTORIES=${MIQOS_STORIES}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/rejections.cmake")
        add_test(NAME optimizer.integration COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:miqos>
            "-DENGINE=${MIQOS_LLAMA_DIR}" "-DSTORIES=${MIQOS_STORIES}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/optimizer.cmake")
    endif()
    add_executable(recommend_benchmark benchmarks/recommend.cpp)
    target_link_libraries(recommend_benchmark PRIVATE miqos_core)
    add_executable(recommend_test tests/recommend_test.cpp)
    add_executable(optimizer_test tests/optimizer_test.cpp)
    target_link_libraries(optimizer_test PRIVATE miqos_core)
    add_test(NAME optimizer.policy COMMAND optimizer_test)
    target_link_libraries(recommend_test PRIVATE miqos_core)
    add_test(NAME planning.policy COMMAND recommend_test)
    set(MIQOS_QWEN "" CACHE FILEPATH "Optional 6A Qwen2.5-Math-7B-Instruct Q4_K_M fixture")
    if(MIQOS_QWEN)
        add_test(NAME planning.qwen_cuda COMMAND recommend_test --qwen "${MIQOS_QWEN}")
    endif()
    set(plan_file "planner fixture-$<CONFIG>.gguf")
    add_test(NAME planning.fixture COMMAND recommend_test "${plan_file}")
    set_tests_properties(planning.fixture PROPERTIES FIXTURES_SETUP inventory)
    add_test(NAME planning.no_authorization COMMAND miqos recommend "${plan_file}")
    add_test(NAME planning.no_fit COMMAND miqos recommend --ram-mib 1 "${plan_file}")
    add_test(NAME planning.invalid COMMAND miqos recommend --context 4294967296 "${plan_file}")
    set_tests_properties(planning.no_authorization planning.no_fit planning.invalid PROPERTIES
        FIXTURES_REQUIRED inventory WILL_FAIL TRUE)

    add_executable(moe_capacity tests/moe_capacity.cpp)
    target_link_libraries(moe_capacity PRIVATE miqos_core)
    add_test(NAME moe.capacity COMMAND moe_capacity)
    add_executable(moe_test tests/moe_test.cpp)
    target_link_libraries(moe_test PRIVATE miqos_core)
    add_test(NAME moe.synthetic COMMAND moe_test "$<CONFIG>")
    set_tests_properties(moe.synthetic PROPERTIES FIXTURES_SETUP moe)
    add_test(NAME moe.shards COMMAND miqos inspect --shards
        "$<CONFIG>-moe-00001-of-00002.gguf" "$<CONFIG>-moe-00002-of-00002.gguf")
    set_tests_properties(moe.shards PROPERTIES FIXTURES_REQUIRED moe PASS_REGULAR_EXPRESSION "Shards: 2")
    add_test(NAME moe.plan COMMAND miqos recommend --shards --task chat --ram-mib 2048 --details
        "$<CONFIG>-model-00001-of-00002.gguf" "$<CONFIG>-model-00002-of-00002.gguf")
    set_tests_properties(moe.plan PROPERTIES FIXTURES_REQUIRED moe PASS_REGULAR_EXPRESSION "Static MoE")
    add_executable(gguf_test tests/gguf_test.cpp)
    target_link_libraries(gguf_test PRIVATE miqos_core)
    add_executable(gguf_benchmark benchmarks/gguf.cpp)
    target_include_directories(gguf_benchmark PRIVATE tests)
    target_link_libraries(gguf_benchmark PRIVATE miqos_core)
    add_test(NAME gguf.reader COMMAND gguf_test)
    set(mixed_file "mixed fixture-$<CONFIG>.gguf")
    add_test(NAME gguf.fixture COMMAND gguf_test "${mixed_file}")
    set_tests_properties(gguf.fixture PROPERTIES FIXTURES_SETUP mixed)
    add_test(NAME gguf.cli COMMAND miqos inspect "${mixed_file}")
    set_tests_properties(gguf.cli PROPERTIES FIXTURES_REQUIRED mixed
        PASS_REGULAR_EXPRESSION "Estimated dense FP16 KV bytes/token: 131072")
    add_test(NAME gguf.invalid COMMAND miqos inspect "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
    set_tests_properties(gguf.invalid PROPERTIES WILL_FAIL TRUE)

    add_test(NAME cli.smoke COMMAND miqos)
    add_test(NAME cli.redirected COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:miqos> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/redirected.cmake)
    add_test(NAME cli.limits COMMAND miqos --ram-mib 1024 --gpu-mib 2048
        --reserve-ram-mib 512 --reserve-gpu-mib 256 --mode responsive)
    set_tests_properties(cli.smoke PROPERTIES PASS_REGULAR_EXPRESSION "Snapshot only")
    set_tests_properties(cli.limits PROPERTIES PASS_REGULAR_EXPRESSION "1024 / 512 / 2048")
    add_test(NAME cli.overflow COMMAND miqos --ram-mib 17592186044416)
    add_test(NAME cli.negative COMMAND miqos --gpu-mib -1)
    set_tests_properties(cli.overflow cli.negative PROPERTIES WILL_FAIL TRUE)

    add_executable(budget_test tests/budget_test.cpp)
    target_link_libraries(budget_test PRIVATE miqos_core)
    add_test(NAME resources.budgets COMMAND budget_test)

    add_executable(nvml_probe_test tests/nvml_probe.cpp)
    target_include_directories(nvml_probe_test PRIVATE src)
    target_link_libraries(nvml_probe_test PRIVATE miqos_core)
    add_test(NAME profile.nvml_fallback COMMAND nvml_probe_test)

    add_executable(profile_test tests/profile_test.cpp)
    target_link_libraries(profile_test PRIVATE miqos_core)
    add_test(NAME profile.live COMMAND profile_test)

    # Substitute the GPU provider without adding test hooks to production.
    add_executable(gpu_fallback_test tests/gpu_fallback_test.cpp src/hardware.cpp)
    target_link_libraries(gpu_fallback_test PRIVATE powrprof)
    target_include_directories(gpu_fallback_test PRIVATE include)
    add_test(NAME profile.gpu_fallback COMMAND gpu_fallback_test)

    add_executable(profile_benchmark benchmarks/profile.cpp)
    target_link_libraries(profile_benchmark PRIVATE miqos_core)
    add_executable(nvml_lifecycle benchmarks/nvml_lifecycle.cpp)
    target_link_libraries(nvml_lifecycle PRIVATE miqos_core)
endif()
