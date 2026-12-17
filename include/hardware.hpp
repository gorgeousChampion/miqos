
#pragma once

#include <cstdint>
#include <string>
#include <map>
#include <variant>
#include "gpu.hpp"

enum class CpuArchitecture {
    x86,
    x86_64,
    arm,
    arm64,
    unknown
};

struct CpuFeatures {
    bool sse42 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
};

struct CpuInfo {
    std::string model;

    CpuArchitecture architecture = CpuArchitecture::unknown;

    std::uint32_t physical_cores = 0;
    std::uint32_t logical_processors = 0;

    std::map<std::uint32_t, std::uint32_t> core_classes;
    // One logical processor per physical core. Only for single-group hosts.
    std::map<std::uint32_t, std::uint64_t> core_masks;

    CpuFeatures features;
    std::optional<std::uint32_t> max_mhz, current_mhz, limit_mhz;
};

struct RamInfo {
    std::uint64_t total_bytes = 0;
    std::uint64_t available_bytes = 0;

    std::uint32_t utilization_percent = 0;
};

struct HardwareProfile {
    CpuInfo cpu;
    RamInfo ram;
    GpuProfile gpu;
    Platform platform = Platform::unknown;
    std::optional<bool> ac_power;
};

struct HardwareError {
    std::string message;
    std::uint32_t system_error = 0;
};

using HardwareResult =
    std::variant<HardwareProfile, HardwareError>;

[[nodiscard]] HardwareResult detect_hardware(GpuProbe probe = GpuProbe::passive);
