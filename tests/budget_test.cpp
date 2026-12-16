#include "budget.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>

using namespace miqos;
constexpr auto gib = 1024 * mib;
constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();

// Keep checks enabled in Release.
#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed: " #expr "\n"; return EXIT_FAILURE; } } while (false)

int main() {
    HardwareProfile profile{};
    profile.ram = {16 * gib, 8 * gib, 50};
    ResourcePolicy policy{{6 * gib, gib}, {6 * gib, 512 * mib}};
    auto result = budget_resources(profile, policy);
    CHECK(result.ram.allowed_bytes == 6 * gib);
    CHECK(result.fits(6 * gib, 0));
    CHECK(!result.fits(6 * gib + 1, 0));
    CHECK(!result.fits(0, 1));

    GpuInfo card{};
    card.kind = GpuKind::discrete;
    card.adapter_luid = 42;
    card.physical_adapter_count = 1;
    card.dedicated_video_bytes = 8 * gib;
    card.shared_system_bytes = 8 * gib;
    card.memory.local = ProcessSegment{7 * gib, gib};
    card.memory.non_local = ProcessSegment{maximum, 0};
    card.memory.dedicated = AdapterUsage{gib, gib};
    card.memory.shared = AdapterUsage{gib, gib};
    GpuInfo integrated = card;
    integrated.adapter_luid = 43;
    integrated.kind = GpuKind::integrated;
    integrated.dedicated_video_bytes = 128 * mib;
    integrated.memory.shared = AdapterUsage{3 * gib, 2 * gib};
    GpuInfo second = card;
    second.adapter_luid = 44;
    second.memory.nvml = DeviceMemory{8 * gib, 3 * gib, 5 * gib};
    profile.gpu.adapters = {card, integrated, second};
    profile.gpu.query_process_id = 10;

    const auto disabled = budget_resources(profile, {});
    CHECK(!disabled.fits(1, 0));
    CHECK(!disabled.fits(0, 1, 42));
    result = budget_resources(profile, policy);
    CHECK(result.options[0].memory.headroom_bytes == 6 * gib);
    CHECK(result.fits(6 * gib, 5 * gib, 42));
    CHECK(!result.fits(0, 5 * gib + 1, 42));
    CHECK(!result.fits(0, 1, 99));
    CHECK(result.fits(0, 2 * gib, 44));
    CHECK(!result.fits(0, 2 * gib + 1, 44));
    CHECK(!result.fits(0, 7 * gib, 42)); // no pooling
    CHECK(result.options[1].memory.allowed_bytes == 4 * gib);
    CHECK(result.fits(gib + 512 * mib, 4 * gib, 43));
    CHECK(!result.fits(gib + 512 * mib + 1, 4 * gib, 43));
    const MemoryRequest combined{5 * gib, 4 * gib, gib, 42};
    CHECK(result.fits(combined));
    CHECK(!result.fits({5 * gib + 1, 4 * gib, gib, 42}));
    CHECK(!result.fits({5 * gib, 4 * gib + 1, gib, 42}));
    CHECK(!result.fits({0, gib, 1, 43}));
    CHECK(!result.fits({0, 0, 1, std::nullopt}));
    CHECK(!result.fits({0, 1, maximum, 42}));
    CHECK(!result.fits_in_engine(combined, 11, nullptr));
    CHECK(!result.fits_in_engine(combined, 10, &result));
    auto engine_profile = profile;
    engine_profile.gpu.query_process_id = 11;
    auto engine = budget_resources(engine_profile, policy);
    CHECK(result.fits_in_engine(combined, 11, &engine));
    CHECK(!result.fits_in_engine(combined, 12, &engine));
    auto& memory = engine_profile.gpu.adapters.front().memory;
    memory.non_local = ProcessSegment{gib, 1};
    engine = budget_resources(engine_profile, policy);
    CHECK(!result.fits_in_engine(combined, 11, &engine));
    memory.non_local.reset();
    CHECK(!budget_resources(engine_profile, policy).fits(combined));
    memory = card.memory;
    memory.shared->committed_bytes = 7 * gib + 1;
    CHECK(!budget_resources(engine_profile, policy).fits(combined));
    memory = card.memory;
    memory.local->budget_bytes = gib;
    engine = budget_resources(engine_profile, policy);
    CHECK(!result.fits_in_engine(combined, 11, &engine));

    policy.responsiveness = Responsiveness::responsive;
    result = budget_resources(profile, policy);
    CHECK(result.ram.allowed_bytes == 5 * gib);
    CHECK(result.options[0].memory.allowed_bytes == 4 * gib + 512 * mib);
    policy.responsiveness = Responsiveness::throughput;
    result = budget_resources(profile, policy);
    CHECK(result.options[0].memory.allowed_bytes == 5 * gib + 256 * mib);

    policy.responsiveness = Responsiveness::balanced;
    auto& gpu = profile.gpu.adapters[0];
    gpu.memory.dedicated->resident_bytes = 6 * gib;
    CHECK(budget_resources(profile, policy).options[0].memory.allowed_bytes == gib);
    gpu.memory.dedicated->committed_bytes = 8 * gib;
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu = card;
    gpu.memory.local->usage_bytes = maximum;
    result = budget_resources(profile, policy);
    CHECK(result.options[0].memory.headroom_bytes == 0ULL);
    CHECK(!result.fits(0, 1, 42));
    gpu.memory.local.reset();
    CHECK(!budget_resources(profile, policy).options[0].memory.headroom_bytes);
    gpu = card;
    gpu.memory.dedicated.reset();
    CHECK(!budget_resources(profile, policy).options[0].memory.headroom_bytes);
    gpu.memory.nvml = second.memory.nvml;
    CHECK(budget_resources(profile, policy).fits(0, 2 * gib, 42));
    gpu.physical_adapter_count = 2;
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu.physical_adapter_count.reset();
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu = card;
    gpu.memory.local->budget_bytes = 0;
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu = card;
    gpu.dedicated_video_bytes = 0;
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu = integrated;
    gpu.memory.shared.reset();
    CHECK(!budget_resources(profile, policy).options[0].memory.headroom_bytes);
    gpu = card;
    gpu.kind = GpuKind::unknown;
    CHECK(!budget_resources(profile, policy).fits(0, 1, 42));
    gpu = card;
    profile.ram.available_bytes = 100 * mib;
    result = budget_resources(profile, policy);
    CHECK(!result.fits(1, 0));
    CHECK(!result.fits(0, 1, 43));
    profile.ram.available_bytes = 8 * gib;
    policy.ram.cap_bytes = 256 * mib;
    policy.gpu.cap_bytes = 128 * mib;
    result = budget_resources(profile, policy);
    CHECK(result.fits(256 * mib, 128 * mib, 42));
    CHECK(!result.fits(256 * mib, 1, 43));
    CHECK(!result.fits(0, 128 * mib + 1, 42));

    policy = {{maximum, maximum}, {maximum, maximum}};
    profile.ram = {maximum, maximum, 0};
    result = budget_resources(profile, policy);
    CHECK(!result.fits(1, 0));
    CHECK(!result.fits(0, 1, 42));
    policy = {{maximum, 0}, {maximum, 0}};
    result = budget_resources(profile, policy);
    CHECK(!result.fits(maximum - gib, 1, 43));
    CHECK(result.fits(maximum - gib - 1, 1, 43));
    return EXIT_SUCCESS;
}
