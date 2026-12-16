#include "gpu_nvml.hpp"
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <bit>
#include <iostream>

int main() {
    auto profile = detect_gpus();
    for (int i = 0; i <= 10; ++i) {
        if (i) {
            probe_nvml(profile.adapters);
            if (std::none_of(profile.adapters.begin(), profile.adapters.end(),
                             [](const auto& gpu) { return gpu.memory.nvml.has_value(); })) return 1;
            for (const auto& gpu : profile.adapters) {
                if (!gpu.memory.warnings.empty()) {
                    const auto& warning = gpu.memory.warnings.front();
                    std::cerr << warning.operation << " " << warning.code << '\n';
                    return 1;
                }
            }
        }
        DWORD handles{};
        PROCESS_MEMORY_COUNTERS_EX counters{};
        if (!GetProcessHandleCount(GetCurrentProcess(), &handles) ||
            !K32GetProcessMemoryInfo(GetCurrentProcess(),
                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) return 1;
        // Take a separate temporary reference only if the DLL is still mapped.
        HMODULE module{};
        int status = -1;
        if (GetModuleHandleExW(0, L"nvml.dll", &module)) {
            const auto count = std::bit_cast<int (*)(unsigned*)>(
                GetProcAddress(module, "nvmlDeviceGetCount_v2"));
            unsigned devices{};
            if (count) status = count(&devices);
            if (!FreeLibrary(module) || status != 1) return 1; // NVML_ERROR_UNINITIALIZED
        }
        std::cout << i << " post_shutdown_count_status=" << status
                  << " handles=" << handles << " private=" << counters.PrivateUsage
                  << " resident=" << counters.WorkingSetSize << '\n';
    }
}
