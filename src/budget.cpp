#include "budget.hpp"

#include <algorithm>

namespace miqos {
namespace {

using Bytes = std::uint64_t;

Bytes remaining(Bytes available, Bytes consumed) {
    return available > consumed ? available - consumed : 0;
}

Budget apply(std::optional<Bytes> headroom, MemoryLimits limits, Bytes margin) {
    const Bytes after_reserve = remaining(headroom.value_or(0), limits.reserve_bytes);
    return {headroom, margin, std::min(limits.cap_bytes, remaining(after_reserve, margin))};
}

std::optional<Bytes> gpu_headroom(const GpuInfo& gpu, Bytes available_ram) {
    const auto& memory = gpu.memory;
    if (gpu.physical_adapter_count != 1u || !memory.local || gpu.kind == GpuKind::unknown) {
        return std::nullopt;
    }

    const auto& local = *memory.local;
    const auto os_limit = remaining(local.budget_bytes, local.usage_bytes);
    if (gpu.kind == GpuKind::integrated) {
        // Charge existing GPU usage against the shared limit only. Windows
        // already excludes resident pages from available physical RAM.
        if (!memory.shared) return std::nullopt;
        const auto used = std::max(memory.shared->committed_bytes, memory.shared->resident_bytes);
        return std::min({os_limit, remaining(gpu.shared_system_bytes, used), available_ram});
    }

    if (!memory.dedicated && !memory.nvml) {
        return std::nullopt;
    }
    Bytes limit = std::min(os_limit, gpu.dedicated_video_bytes);
    if (memory.dedicated) {
        const auto& usage = *memory.dedicated;
        limit = std::min(limit, remaining(gpu.dedicated_video_bytes,
                                          std::max(usage.committed_bytes, usage.resident_bytes)));
    }
    if (memory.nvml) {
        const auto& device = *memory.nvml;
        limit = std::min({limit, device.free_bytes, remaining(device.total_bytes, device.used_bytes)});
    }
    return limit;
}

} // namespace

Resources budget_resources(const HardwareProfile& profile, const ResourcePolicy& policy) {
    Bytes ram_margin = 1024 * mib;
    Bytes gpu_margin = 512 * mib;
    switch (policy.responsiveness) {
        case Responsiveness::responsive:
            ram_margin *= 2;
            gpu_margin *= 2;
            break;
        case Responsiveness::throughput:
            ram_margin /= 2;
            gpu_margin /= 2;
            break;
        case Responsiveness::balanced:
            break;
    }
    const auto available = std::min(profile.ram.available_bytes, profile.ram.total_bytes);
    Resources result{apply(available, policy.ram, ram_margin), {}};
    for (const auto& gpu : profile.gpu.adapters) {
        auto budget = apply(gpu_headroom(gpu, available), policy.gpu, gpu_margin);
        auto host_limit = result.ram.allowed_bytes;
        if (gpu.kind == GpuKind::integrated) {
            // Both extra workload reserves must survive a combined placement.
            host_limit = apply(remaining(available, policy.gpu.reserve_bytes),
                               policy.ram, ram_margin).allowed_bytes;
            budget.allowed_bytes = std::min(budget.allowed_bytes, host_limit);
        }
        result.options.push_back({gpu.adapter_luid, gpu.kind, budget, host_limit});
    }
    return result;
}

bool Resources::fits(Bytes host_bytes, Bytes gpu_bytes, std::optional<Bytes> luid) const {
    if (host_bytes > ram.allowed_bytes) {
        return false;
    }
    if (!luid) {
        return gpu_bytes == 0;
    }
    const auto match = std::find_if(options.begin(), options.end(),
        [&](const GpuOption& option) { return option.adapter_luid == *luid; });
    return match != options.end() && gpu_bytes <= match->memory.allowed_bytes &&
           host_bytes <= match->host_limit_bytes &&
           (match->kind != GpuKind::integrated || gpu_bytes <= match->host_limit_bytes - host_bytes);
}

} // namespace miqos
