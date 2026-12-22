#include "execution.hpp"
#define NOMINMAX
#include <stdexcept>
#include "idle.hpp"

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc == 3 && std::wstring_view(argv[1]) == L"--vendor-snapshot")
            return miqos::execution::vendor_snapshot(argv[2]);
        idle_measure("entry");
        for (const auto probe : {GpuProbe::passive, GpuProbe::windows, GpuProbe::include_nvml}) {
            {
                auto result = miqos::execution::parent_snapshot(probe, true);
                if (auto* error = std::get_if<HardwareError>(&result)) throw std::runtime_error(error->message);
                auto registry = miqos::planning::default_registry();
                if (registry.backends.empty()) return 1;
            }
            idle_measure(probe == GpuProbe::passive ? "passive" : probe == GpuProbe::windows ? "windows" : "nvml");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
