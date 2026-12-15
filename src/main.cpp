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
        // Start hardware profiling timer
        const auto start =
            std::chrono::steady_clock::now();

        const HardwareResult result = detect_hardware();

        // Stop hardware profiling timer
        const auto end =
            std::chrono::steady_clock::now();

        const double profiling_ms =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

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

        print_overhead(profiling_ms);

        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) {
        std::cerr << "Unexpected error: "
                  << error.what() << '\n';

        return EXIT_FAILURE;
    }
}
