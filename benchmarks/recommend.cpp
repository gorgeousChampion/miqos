#include "recommend.hpp"

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void memory(const char* stage) {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(),
        reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
        throw std::runtime_error("Process memory unavailable");
    std::cout << stage << " peak_ws_bytes=" << counters.PeakWorkingSetSize
              << " ws_bytes=" << counters.WorkingSetSize << " private_bytes=" << counters.PrivateUsage << '\n';
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    using namespace miqos;
    using namespace miqos::planning;
    if (argc != 3) return 1;
    const bool live = std::wstring_view(argv[1]) == L"gpu";
    if (!live && std::wstring_view(argv[1]) != L"cpu") return 1;
    Request r;
    r.task = Task::math;
    r.preferred_context = 4096;
    r.limits.ram.cap_bytes = 8192 * mib;
    if (live) r.limits.gpu.cap_bytes = 7000 * mib;
    const auto registry = default_registry();
    auto start = Clock::now();
    const auto profile = detect_hardware(live ? GpuProbe::windows : GpuProbe::passive);
    std::cout << "hardware_ms=" << elapsed_ms(start) << '\n';
    const auto* h = std::get_if<HardwareProfile>(&profile);
    if (!h) return 1;
    start = Clock::now();
    auto result = gguf::inspect(argv[2]);
    std::cout << "inspect_ms=" << elapsed_ms(start) << '\n';
    auto* inspection = std::get_if<gguf::Inspection>(&result);
    if (!inspection) return 1;
    std::array<Model,1> inventory{Model{"inventory", std::move(*inspection), {}, 0}};
    std::vector<Acceleration> devices;
    if (live) {
        memory("before_compute_probe");
        start = Clock::now();
        devices = probe_vulkan(h->gpu);
        std::cout << "vulkan_ms=" << elapsed_ms(start) << " devices=" << devices.size() << '\n';
    }
    memory("before_planning");
    // Hold the inventory, capabilities and budget snapshot constant.
    std::array<double, 100> times{};
    for (std::size_t i = 0; i <= times.size(); ++i) {
        start = Clock::now();
        const auto report = recommend(*h, inventory, r, registry, devices);
        const auto ms = elapsed_ms(start);
        if (i == 0) {
            std::cout << "first_ms=" << ms << " evaluated=" << report.evaluated
                      << " feasible=" << report.feasible << " plans=" << report.plans.size() << '\n';
        } else times[i - 1] = ms;
    }
    std::sort(times.begin(), times.end());
    std::cout << "warm_ms min=" << times.front() << " median=" << (times[49] + times[50]) / 2
              << " p95=" << times[94] << " max=" << times.back() << '\n';
    memory("after_planning");
}
