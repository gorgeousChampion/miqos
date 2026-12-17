#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

enum class GpuKind { unknown, integrated, discrete };
enum class Platform { unknown, desktop, mobile };

struct GpuTelemetry {
    std::optional<std::uint32_t> enforced_mw, draw_mw, graphics_mhz, memory_mhz, temperature_deci_c;
    std::optional<std::uint64_t> max_bandwidth_bps; // bytes per second
};
enum class GpuProbe { passive, windows, include_nvml };
enum class MemoryErrorDomain { hresult, ntstatus, win32, nvml, validation };

struct MemoryError {
    std::string operation;
    MemoryErrorDomain domain;
    std::uint32_t code;
};

struct ProcessSegment {
    std::uint64_t budget_bytes;
    std::uint64_t usage_bytes;
};

struct AdapterUsage {
    std::uint64_t committed_bytes;
    std::uint64_t resident_bytes;
};

struct DeviceMemory {
    std::uint64_t total_bytes;
    std::uint64_t free_bytes;
    std::uint64_t used_bytes;
};

// Each field is a separate query. Missing and measured zero are different.
struct GpuMemorySnapshot {
    std::optional<ProcessSegment> local;
    std::optional<ProcessSegment> non_local;
    std::optional<AdapterUsage> dedicated;
    std::optional<AdapterUsage> shared;
    std::optional<DeviceMemory> nvml;
    std::vector<MemoryError> warnings;
};

struct GpuInfo {
    std::string model;

    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;

    std::uint64_t adapter_luid = 0;

    std::uint64_t dedicated_video_bytes = 0;
    std::uint64_t dedicated_system_bytes = 0;
    std::uint64_t shared_system_bytes = 0;
    GpuKind kind = GpuKind::unknown;
    std::optional<std::uint32_t> physical_adapter_count;
    GpuMemorySnapshot memory;
    std::optional<bool> detachable;
    Platform deployment = Platform::unknown;
    std::string pci_address; // bus:device.function, no domain supplied by D3DKMT
    std::optional<std::uint64_t> driver_version;
    GpuTelemetry telemetry;
};

struct GpuError {
    std::string message;
    std::uint32_t error_code = 0;
};

struct GpuProfile {
    std::vector<GpuInfo> adapters;
    std::vector<GpuError> errors;

    bool discovery_complete = false;
    std::uint32_t query_process_id = 0;
};

[[nodiscard]] GpuProfile detect_gpus(GpuProbe probe = GpuProbe::passive);
