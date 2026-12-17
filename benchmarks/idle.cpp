#include "optimizer.hpp"
#define NOMINMAX
#include <stdexcept>
#include "idle.hpp"

int main() {
    try {
        idle_measure("entry");
        for (const auto probe : {GpuProbe::passive, GpuProbe::windows, GpuProbe::include_nvml}) {
            {
                auto result = detect_hardware(probe);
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
