#include "budget.hpp"

#include <windows.h>
#include <psapi.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>

// One snapshot per process so each sample includes first-use DXGI work.
int main(int argc, char** argv) {
    const std::string_view mode = argc == 1 ? "passive" : argv[1];
    if (mode != "passive" && mode != "windows" && mode != "nvml") return EXIT_FAILURE;
    const auto probe = mode == "nvml" ? GpuProbe::include_nvml :
                       mode == "windows" ? GpuProbe::windows : GpuProbe::passive;
    const miqos::ResourcePolicy policy{{4096 * miqos::mib, 0},
        {probe == GpuProbe::passive ? 0 : 6144 * miqos::mib, 0}};
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto result = detect_hardware(probe);

    if (const auto* error = std::get_if<HardwareError>(&result)) {
        std::cerr << error->message << " (" << error->system_error << ")\n";
        return EXIT_FAILURE;
    }
    const auto& profile = std::get<HardwareProfile>(result);
    const auto resources = miqos::budget_resources(profile, policy);
    const auto elapsed = Clock::now() - start;
    const auto& gpu = profile.gpu;
    bool has_nvml = false;
    for (std::size_t i = 0; i < gpu.adapters.size(); ++i) {
        const auto& memory = gpu.adapters[i].memory;
        has_nvml |= memory.nvml.has_value();
        if (!memory.warnings.empty() ||
            (probe != GpuProbe::passive && !resources.options[i].memory.headroom_bytes)) {
            std::cerr << "Incomplete memory data for " << gpu.adapters[i].model << '\n';
            for (const auto& warning : memory.warnings) {
                std::cerr << warning.operation << " (" << warning.code << ")\n";
            }
            return EXIT_FAILURE;
        }
    }
    if (mode == "nvml" && !has_nvml) {
        std::cerr << "No NVML reading\n";
        return EXIT_FAILURE;
    }
    if (!gpu.discovery_complete) {
        std::cerr << "Incomplete GPU discovery, discarding sample\n";
        for (const auto& error : gpu.errors) {
            std::cerr << error.message << " (" << error.error_code << ")\n";
        }
        return EXIT_FAILURE;
    }

    PROCESS_MEMORY_COUNTERS_EX memory{};
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory))) {
        const auto error = GetLastError();
        std::cerr << "Process memory query failed (" << error << ")\n";
        return EXIT_FAILURE;
    }

    std::cout << std::chrono::duration<double, std::milli>(elapsed).count()
              << ',' << memory.PeakWorkingSetSize
              << ',' << memory.PrivateUsage
              << ',' << gpu.adapters.size()
              << ',' << memory.WorkingSetSize << '\n';
    return EXIT_SUCCESS;
}
