cmake_minimum_required(VERSION 3.20)

project(miqos LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(miqos
    src/main.cpp
    src/hardware.cpp
    src/gpu_dxgi.cpp
)

target_include_directories(miqos PRIVATE include)

target_link_libraries(miqos PRIVATE dxgi)

if(MSVC)
    target_compile_options(miqos PRIVATE /W4)
endif()