cmake_minimum_required(VERSION 3.20)

project(miqos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4)
endif()

add_library(miqos_core STATIC
    src/hardware.cpp
    src/gpu_dxgi.cpp
)
target_include_directories(miqos_core PUBLIC include)
target_link_libraries(miqos_core PRIVATE dxgi)

add_executable(miqos src/main.cpp)
target_link_libraries(miqos PRIVATE miqos_core)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cli.smoke COMMAND miqos)

    add_executable(profile_test tests/profile_test.cpp)
    target_link_libraries(profile_test PRIVATE miqos_core)
    add_test(NAME profile.live COMMAND profile_test)

    # Substitute the GPU provider without adding test hooks to production.
    add_executable(gpu_fallback_test tests/gpu_fallback_test.cpp src/hardware.cpp)
    target_include_directories(gpu_fallback_test PRIVATE include)
    add_test(NAME profile.gpu_fallback COMMAND gpu_fallback_test)

    add_executable(profile_benchmark benchmarks/profile.cpp)
    target_link_libraries(profile_benchmark PRIVATE miqos_core)
endif()
