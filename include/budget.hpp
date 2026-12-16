#pragma once

#include "hardware.hpp"

namespace miqos {

inline constexpr std::uint64_t mib = 1ULL << 20;
enum class Responsiveness { responsive, balanced, throughput };

struct MemoryLimits {
    std::uint64_t cap_bytes = 0;
    std::uint64_t reserve_bytes = 0;
};

struct ResourcePolicy {
    MemoryLimits ram;
    MemoryLimits gpu;
    Responsiveness responsiveness = Responsiveness::balanced;
};

struct Budget {
    std::optional<std::uint64_t> headroom_bytes;
    std::uint64_t margin_bytes;
    std::uint64_t allowed_bytes;
};

// Each option is a single-adapter alternative. Shared GPU allocations
// consume the same RAM allowance as host allocations.
struct GpuOption {
    std::uint64_t adapter_luid;
    GpuKind kind;
    Budget memory;
    std::uint64_t host_limit_bytes;
    std::uint64_t non_local_limit_bytes;
};

// Disjoint additional allocations for ONE placement. An iGPU's local bytes
// are already shared. Non-local bytes are for a discrete adapter only.
struct MemoryRequest {
    std::uint64_t host_bytes;
    std::uint64_t local_bytes;
    std::uint64_t non_local_bytes;
    std::optional<std::uint64_t> luid;
};

struct Resources {
    Budget ram;
    std::vector<GpuOption> options;
    std::uint32_t query_process_id;

    // Estimate for the querying process only.
    [[nodiscard]] bool fits(const MemoryRequest& request) const;
    [[nodiscard]] bool fits(std::uint64_t host_bytes, std::uint64_t gpu_bytes,
                            std::optional<std::uint64_t> luid = std::nullopt) const {
        return fits({host_bytes, gpu_bytes, 0, luid});
    }
    [[nodiscard]] bool fits_in_engine(const MemoryRequest& request, std::uint32_t engine_pid,
                                      const Resources* fresh_engine) const;
};

[[nodiscard]] Resources budget_resources(const HardwareProfile& profile,
                                         const ResourcePolicy& policy);

} // namespace miqos
