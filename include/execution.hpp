#pragma once
#include "optimizer.hpp"
#include <stop_token>

namespace miqos::execution {

struct Options {
    std::filesystem::path engine, model, prompt_file;
    std::wstring prompt;
    std::uint32_t tokens = 64;
    planning::Target target = planning::Target::vulkan;
    bool telemetry = false, details = false;
    bool automatic = false, fixed_backend = false, capacity = false;
    optimization::Options optimization;
    std::filesystem::path history;
    bool persist = true, profile_check{}, recalibrate{};
    std::string recalibrate_id;
    double model_verified_ms{};
    bool static_moe{};
    std::optional<optimization::Loading> loading;
    planning::Bytes lock_limit{};
    std::optional<planning::Count> gpu_blocks, cpu_expert_blocks;
};

// The command owns the console. No engine is loaded in this process.
void parent_telemetry(GpuProfile&, bool details = false);
HardwareResult parent_snapshot(GpuProbe, bool details = false);
int vendor_snapshot(std::wstring_view);
void list_engines();
int run(const HardwareProfile&, const planning::Request&, Options, std::stop_token = {});
int worker(std::wstring_view mapping);
} // namespace miqos::execution
