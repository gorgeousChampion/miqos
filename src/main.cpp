#include "hardware.hpp"
#include <iostream>
#include <iomanip>
#include <exception>
#include <cstdlib>

static const char* architecture_name(
    CpuArchitecture architecture
) {
    switch (architecture) {
        case CpuArchitecture::x86_64:
            return "x86-64";

        case CpuArchitecture::x86:
            return "x86";

        case CpuArchitecture::arm64:
            return "ARM64";

        case CpuArchitecture::arm:
            return "ARM";

        default:
            return "Unknown";
    }
}

static const char* feature_status(bool supported) {
    return supported ? "Supported" : "Not supported";
}

static const char* gpu_vendor_name(
    std::uint32_t vendor_id
) {
    switch (vendor_id) {
        case 0x10DE:
            return "NVIDIA";

        case 0x1002:
            return "AMD";

        case 0x8086:
            return "Intel";

        default:
            return "Unknown vendor";
    }
}

static void print_gpus(const GpuProfile& profile) {
    constexpr double gib = 1024.0 * 1024 * 1024;

    std::cout << "\n--- GRAPHICS ---\n";

    std::cout << "Detected adapters: "
              << profile.adapters.size() << '\n';

    std::cout << "Discovery: "
              << (profile.discovery_complete
                    ? "Complete"
                    : "Incomplete")
              << '\n';

    for (const auto& gpu : profile.adapters) {
        std::cout << "\nGPU model: "
                  << gpu.model << '\n';

        std::cout << "Vendor: "
                  << gpu_vendor_name(gpu.vendor_id)
                  << '\n';

        std::cout << "Vendor ID: 0x"
                  << std::hex << gpu.vendor_id
                  << std::dec << '\n';

        std::cout << "Device ID: 0x"
                  << std::hex << gpu.device_id
                  << std::dec << '\n';

        std::cout << "Adapter LUID: 0x"
                  << std::hex << gpu.adapter_luid
                  << std::dec << '\n';

        std::cout << std::fixed << std::setprecision(2);

        std::cout << "Dedicated video memory: "
                  << gpu.dedicated_video_bytes / gib
                  << " GiB\n";

        std::cout << "Dedicated system memory: "
                  << gpu.dedicated_system_bytes / gib
                  << " GiB\n";

        std::cout << "Shared system memory: "
                  << gpu.shared_system_bytes / gib
                  << " GiB\n";
    }

    for (const auto& error : profile.errors) {
        std::cerr << "GPU warning: "
                  << error.message;

        if (error.error_code != 0) {
            std::cerr << " (HRESULT: 0x"
                      << std::hex << error.error_code
                      << std::dec << ')';
        }

        std::cerr << '\n';
    }
}

static void print_hardware(const HardwareProfile& profile) {
    constexpr double gib = 1024.0 * 1024 * 1024;

    const auto& ram = profile.ram;
    const auto& cpu = profile.cpu;

    std::cout << "\n--- MEMORY ---\n";

    std::cout << std::fixed << std::setprecision(2);

    std::cout << "Total RAM: "
              << ram.total_bytes / gib << " GiB\n";

    std::cout << "Available RAM: "
              << ram.available_bytes / gib << " GiB\n";

    std::cout << "RAM utilization: "
              << ram.utilization_percent << "%\n";

    std::cout << "\n--- PROCESSOR ---\n";

    std::cout << "CPU model: "
              << cpu.model << '\n';

    std::cout << "CPU architecture: "
              << architecture_name(cpu.architecture) << '\n';

    std::cout << "Logical processors: "
              << cpu.logical_processors << '\n';

    std::cout << "Physical cores: "
              << cpu.physical_cores << '\n';

    if (cpu.core_classes.size() == 1) {
        std::cout << "CPU core classes: 1 reported\n";
    }
    else if (cpu.core_classes.size() > 1) {
        std::cout << "Heterogeneous CPU topology detected\n";

        const auto lowest_class =
            cpu.core_classes.begin()->first;

        const auto highest_class =
            cpu.core_classes.rbegin()->first;

        for (const auto& entry : cpu.core_classes) {
            std::cout << "Core class "
                      << entry.first << ": "
                      << entry.second << " cores";

            if (entry.first == highest_class) {
                std::cout << " (Higher performance)";
            }
            else if (entry.first == lowest_class) {
                std::cout << " (Higher efficiency)";
            }

            std::cout << '\n';
        }
    }

    std::cout << "\n--- CPU FEATURES ---\n";

    std::cout << "SSE4.2: "
              << feature_status(cpu.features.sse42) << '\n';

    std::cout << "AVX: "
              << feature_status(cpu.features.avx) << '\n';

    std::cout << "AVX2: "
              << feature_status(cpu.features.avx2) << '\n';

    std::cout << "FMA: "
              << feature_status(cpu.features.fma) << '\n';

    std::cout << "AVX-512F: "
              << feature_status(cpu.features.avx512f) << '\n';
}

int main() {
    std::cout << "miqos - Hardware Profiler\n\n";

    try {
        const HardwareResult result = detect_hardware();

        if (const auto* error =
                std::get_if<HardwareError>(&result)) {

            std::cerr << "Hardware detection failed: "
                      << error->message << '\n';

            if (error->system_error != 0) {
                std::cerr << "Windows error code: "
                          << error->system_error << '\n';
            }

            return EXIT_FAILURE;
        }

        const auto& profile =
            std::get<HardwareProfile>(result);

        print_hardware(profile);
        print_gpus(profile.gpu);

        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) {
        std::cerr << "Unexpected error: "
                  << error.what() << '\n';

        return EXIT_FAILURE;
    }
}