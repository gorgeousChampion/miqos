cmake_minimum_required(VERSION 3.20)

project(LocalAI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(local-ai
    src/main.cpp
    src/hardware.cpp
)

target_include_directories(local-ai PRIVATE include)