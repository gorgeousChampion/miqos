#include "hardware.hpp"

#include <cstdlib>
#include <iostream>
#include <set>

int main() {
    const auto result = detect_hardware(GpuProbe::windows);
    if (const auto* error = std::get_if<HardwareError>(&result)) {
        std::cerr << error->message << " (" << error->system_error << ")\n";
        return EXIT_FAILURE;
    }

    const auto& [cpu, ram, gpu, platform, ac] = std::get<HardwareProfile>(result);
    if (ram.total_bytes == 0 || ram.available_bytes > ram.total_bytes ||
        ram.utilization_percent > 100) {
        std::cerr << "Invalid physical memory snapshot\n";
        return EXIT_FAILURE;
    }

    std::uint64_t classified = 0;
    for (const auto& entry : cpu.core_classes) {
        classified += entry.second;
    }
    if (cpu.model.empty() || cpu.architecture == CpuArchitecture::unknown ||
        cpu.physical_cores == 0 || cpu.physical_cores > cpu.logical_processors ||
        classified != cpu.physical_cores) {
        std::cerr << "Inconsistent CPU identification or topology\n";
        return EXIT_FAILURE;
    }

    const auto& features = cpu.features;
    if (!features.avx && (features.avx2 || features.fma || features.avx512f)) {
        std::cerr << "AVX-dependent feature reported without usable AVX\n";
        return EXIT_FAILURE;
    }

    if (gpu.discovery_complete != gpu.errors.empty()) {
        std::cerr << "GPU discovery status disagrees with diagnostics\n";
        return EXIT_FAILURE;
    }
    for (const auto& error : gpu.errors) {
        std::cerr << "GPU warning: " << error.message << " (" << error.error_code << ")\n";
        if (error.message.empty()) {
            return EXIT_FAILURE;
        }
    }

    std::set<std::uint64_t> identifiers;
    for (const auto& adapter : gpu.adapters) {
        const auto& memory = adapter.memory;
        if (memory.nvml || (memory.warnings.empty() &&
            (!memory.local || !memory.non_local || !memory.dedicated || !memory.shared ||
             adapter.kind == GpuKind::unknown || !adapter.physical_adapter_count))) {
            std::cerr << "Unexpected provider or missing memory diagnostics\n";
            return EXIT_FAILURE;
        }
        if (adapter.model.empty() || !identifiers.insert(adapter.adapter_luid).second) {
            std::cerr << "Missing adapter name or duplicate adapter LUID\n";
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
