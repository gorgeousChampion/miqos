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
    Resources result{apply(available, policy.ram, ram_margin), {}, profile.gpu.query_process_id};
    for (const auto& gpu : profile.gpu.adapters) {
        auto budget = apply(gpu_headroom(gpu, available), policy.gpu, gpu_margin);
        auto host_limit = result.ram.allowed_bytes;
        if (gpu.kind == GpuKind::integrated) {
            // Both extra workload reserves must survive a combined placement.
            host_limit = apply(remaining(available, policy.gpu.reserve_bytes),
                               policy.ram, ram_margin).allowed_bytes;
            budget.allowed_bytes = std::min(budget.allowed_bytes, host_limit);
        }
        Bytes non_local = 0;
        if (gpu.kind == GpuKind::discrete && gpu.memory.shared && gpu.memory.non_local) {
            const auto& shared = *gpu.memory.shared;
            const auto& segment = *gpu.memory.non_local;
            const auto shared_free = remaining(gpu.shared_system_bytes,
                std::max(shared.committed_bytes, shared.resident_bytes));
            non_local = std::min({shared_free, host_limit, budget.allowed_bytes,
                                  remaining(segment.budget_bytes, segment.usage_bytes)});
        }
        result.options.push_back({gpu.adapter_luid, gpu.kind, budget, host_limit, non_local});
    }
    return result;
}

bool Resources::fits(const MemoryRequest& request) const {
    const auto& [host, local, shared, luid] = request;
    if (host > ram.allowed_bytes) return false;
    if (!luid) {
        return local == 0 && shared == 0;
    }
    const auto matches = [&](const GpuOption& option) { return option.adapter_luid == *luid; };
    const auto match = std::find_if(options.begin(), options.end(), matches);
    if (match == options.end() || std::count_if(options.begin(), options.end(), matches) != 1 ||
        !match->memory.headroom_bytes || host > match->host_limit_bytes ||
        local > match->memory.allowed_bytes || shared > match->memory.allowed_bytes - local ||
        shared > match->non_local_limit_bytes) {
        return false;
    }
    const Bytes ram_backed = match->kind == GpuKind::integrated ? local : shared;
    return ram_backed <= match->host_limit_bytes - host;
}

bool Resources::fits_in_engine(const MemoryRequest& request, std::uint32_t engine_pid,
                               const Resources* fresh_engine) const {
    return fresh_engine && query_process_id && engine_pid && engine_pid != query_process_id &&
           fresh_engine->query_process_id == engine_pid && fits(request) && fresh_engine->fits(request);
}

} // namespace miqos
