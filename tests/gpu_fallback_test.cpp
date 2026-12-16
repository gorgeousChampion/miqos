#include "hardware.hpp"

#include <cstdlib>
#include <iostream>

namespace {
GpuProfile fixture;
}

GpuProfile detect_gpus(GpuProbe) {
    return fixture;
}

static bool check_snapshot() {
    const auto result = detect_hardware();
    const auto* profile = std::get_if<HardwareProfile>(&result);
    if (!profile || profile->cpu.physical_cores == 0 || profile->ram.total_bytes == 0) {
        std::cerr << "Lost CPU or RAM profile during GPU discovery\n";
        return false;
    }

    const auto& gpu = profile->gpu;
    if (gpu.discovery_complete != fixture.discovery_complete ||
        gpu.errors.size() != fixture.errors.size() ||
        gpu.adapters.size() != fixture.adapters.size()) {
        std::cerr << "Lost GPU discovery state\n";
        return false;
    }
    if (!fixture.errors.empty() &&
        (gpu.errors.front().message != fixture.errors.front().message ||
         gpu.errors.front().error_code != fixture.errors.front().error_code)) {
        std::cerr << "Lost provider diagnostic\n";
        return false;
    }
    if (!fixture.adapters.empty() &&
        gpu.adapters.front().adapter_luid != fixture.adapters.front().adapter_luid) {
        std::cerr << "Lost adapter identity on partial discovery\n";
        return false;
    }
    return true;
}

int main() {
    fixture.discovery_complete = true;
    if (!check_snapshot()) {
        return EXIT_FAILURE;
    }

    fixture.discovery_complete = false;
    fixture.errors.push_back({"Simulated provider failure", 0x80004005u});
    if (!check_snapshot()) {
        return EXIT_FAILURE;
    }

    GpuInfo adapter{};
    adapter.model = "Test adapter";
    adapter.adapter_luid = 0x123456789abcdef0ULL;
    fixture.adapters.push_back(adapter);
    return check_snapshot() ? EXIT_SUCCESS : EXIT_FAILURE;
}
