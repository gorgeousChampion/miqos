#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct GpuInfo {
    std::string model;

    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;

    std::uint64_t adapter_luid = 0;

    std::uint64_t dedicated_video_bytes = 0;
    std::uint64_t dedicated_system_bytes = 0;
    std::uint64_t shared_system_bytes = 0;
};

struct GpuError {
    std::string message;
    std::uint32_t error_code = 0;
};

struct GpuProfile {
    std::vector<GpuInfo> adapters;
    std::vector<GpuError> errors;

    bool discovery_complete = false;
};

[[nodiscard]] GpuProfile detect_gpus();