#include "nvml_detail.hpp"
#include "budget.hpp"

#include <cstdlib>
#include <iostream>
#include <string_view>

namespace nvml {
struct Handle { unsigned bus; };
}

namespace {
using namespace nvml;
Handle handles[]{{1}, {2}};
int loads = 0;
int shutdowns = 0;
int init_status = 0;
int read_status = 0;

HMODULE WINAPI missing(LPCWSTR name, HANDLE, DWORD flags) {
    if (std::wstring_view(name) == L"nvml.dll" && flags == LOAD_LIBRARY_SEARCH_SYSTEM32) ++loads;
    SetLastError(ERROR_MOD_NOT_FOUND);
    return nullptr;
}

std::optional<Address> address(GpuInfo& gpu) {
    return Address{static_cast<unsigned>(gpu.adapter_luid), 0, 0};
}

const Api api{
    [] { return init_status; },
    [] { ++shutdowns; return 0; },
    [](unsigned* count) { *count = 2; return 0; },
    [](unsigned i, Device* device) { *device = &handles[i]; return 0; },
    [](Device device, Pci* pci) {
        pci->product = 0x28e010de;
        pci->bus = device->bus;
        pci->id[0] = '.';
        pci->id[1] = '0';
        return 0;
    },
    [](Device device, DeviceMemory* memory) {
        *memory = {100, 100 - device->bus, device->bus};
        return read_status;
    }
};
}

#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed: " #expr "\n"; return EXIT_FAILURE; } } while (false)

int main() {
    GpuInfo gpu{};
    gpu.vendor_id = 0x8086;
    nvml::load({&gpu, 1}, missing);
    CHECK(loads == 0);
    gpu.vendor_id = 0x10de;
    gpu.device_id = 0x28e0;
    gpu.kind = GpuKind::discrete;
    gpu.physical_adapter_count = 1;
    gpu.memory.local = ProcessSegment{100, 20};
    gpu.memory.nvml = DeviceMemory{100, 50, 50};
    nvml::load({&gpu, 1}, missing);
    CHECK(loads == 1 && !gpu.memory.nvml);
    CHECK(gpu.memory.local && gpu.memory.local->budget_bytes == 100);
    CHECK(gpu.memory.warnings.size() == 1);
    CHECK(gpu.memory.warnings.front().domain == MemoryErrorDomain::win32);
    CHECK(gpu.memory.warnings.front().code == ERROR_MOD_NOT_FOUND);
    HardwareProfile fallback{};
    fallback.gpu.adapters.push_back(gpu);
    auto& windows = fallback.gpu.adapters.front();
    windows.dedicated_video_bytes = 4096 * miqos::mib;
    windows.memory.dedicated = AdapterUsage{};
    windows.memory.local = ProcessSegment{2048 * miqos::mib, 0};
    const miqos::ResourcePolicy policy{{}, {2048 * miqos::mib, 0}};
    CHECK(miqos::budget_resources(fallback, policy).options.front().memory.allowed_bytes ==
          1536 * miqos::mib);

    gpu.memory.warnings.clear();
    gpu.adapter_luid = 2;
    GpuInfo pair[]{gpu, gpu};
    pair[1].adapter_luid = 1;
    nvml::collect(pair, api, address);
    CHECK(shutdowns == 1);
    CHECK(pair[0].memory.nvml && pair[0].memory.nvml->used_bytes == 2);
    CHECK(pair[1].memory.nvml && pair[1].memory.nvml->used_bytes == 1);

    init_status = 9;
    nvml::collect({&gpu, 1}, api, address);
    CHECK(shutdowns == 1 && !gpu.memory.nvml && gpu.memory.warnings.back().code == 9);
    init_status = 0;
    read_status = 3;
    nvml::collect({&gpu, 1}, api, address);
    CHECK(shutdowns == 2 && !gpu.memory.nvml && gpu.memory.warnings.back().code == 3);
    read_status = 0;
    handles[0].bus = 2;
    nvml::collect({&gpu, 1}, api, address);
    CHECK(shutdowns == 3 && !gpu.memory.nvml);
    CHECK(gpu.memory.warnings.back().domain == MemoryErrorDomain::validation);
    auto failing = api;
    failing.count = [](unsigned*) { return 4; };
    nvml::collect({&gpu, 1}, failing, address);
    CHECK(shutdowns == 4 && gpu.memory.warnings.back().code == 4);
    failing.shutdown = [] { ++shutdowns; return 7; };
    nvml::collect({&gpu, 1}, failing, address);
    CHECK(shutdowns == 5 && gpu.memory.warnings.back().operation == "nvmlShutdown");
    auto telemetry = api;
    handles[0].bus = 1;
    telemetry.power_limit = [](Device, unsigned* value) { *value = 80000; return 0; };
    telemetry.draw = [](Device, unsigned*) { return 3; };
    telemetry.clock = [](Device, unsigned domain, unsigned* value) { *value = domain ? 4000 : 500; return 0; };
    nvml::collect({&gpu, 1}, telemetry, address);
    CHECK(gpu.telemetry.enforced_mw == 80000u && !gpu.telemetry.draw_mw);
    CHECK(gpu.telemetry.graphics_mhz == 500u && gpu.telemetry.memory_mhz == 4000u);
    CHECK(gpu.memory.warnings.back().code == 7);
    return EXIT_SUCCESS;
}
