#pragma once
#include "recommend.hpp"
#include <stop_token>

namespace miqos::execution {

struct Options {
    std::filesystem::path engine, model;
    std::wstring prompt;
    std::uint32_t tokens = 64;
    planning::Target target = planning::Target::vulkan;
    bool telemetry = false, details = false;
};

// The command owns the console. No engine is loaded in this process.
int run(const HardwareProfile&, const planning::Request&, const Options&, std::stop_token = {});
int worker(std::wstring_view mapping);
} // namespace miqos::execution
