#include "hardware.hpp"

#include <windows.h>
#include <psapi.h>

#include <chrono>
#include <cstdlib>
#include <iostream>

// One snapshot per process so each sample includes first-use DXGI work.
int main() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto result = detect_hardware();
    const auto elapsed = Clock::now() - start;

    if (const auto* error = std::get_if<HardwareError>(&result)) {
        std::cerr << error->message << " (" << error->system_error << ")\n";
        return EXIT_FAILURE;
    }
    const auto& gpu = std::get<HardwareProfile>(result).gpu;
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
              << ',' << gpu.adapters.size() << '\n';
    return EXIT_SUCCESS;
}
