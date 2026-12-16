#include "nvml_detail.hpp"

#include <d3dkmthk.h>

#include <algorithm>
#include <bit>
#include <string_view>

namespace nvml {
namespace {

bool eligible(const GpuInfo& gpu) {
    return gpu.vendor_id == 0x10de && gpu.kind != GpuKind::integrated &&
           gpu.physical_adapter_count.value_or(1u) == 1u;
}

void warn_all(std::span<GpuInfo> adapters, const MemoryError& warning) {
    for (auto& gpu : adapters) {
        if (eligible(gpu)) gpu.memory.warnings.push_back(warning);
    }
}

std::optional<Address> windows_address(GpuInfo& gpu) {
    D3DKMT_OPENADAPTERFROMLUID open{};
    open.AdapterLuid = std::bit_cast<LUID>(gpu.adapter_luid);
    auto status = D3DKMTOpenAdapterFromLuid(&open);
    if (status < 0) {
        gpu.memory.warnings.push_back({"D3DKMTOpenAdapterFromLuid",
            MemoryErrorDomain::ntstatus, static_cast<std::uint32_t>(status)});
        return std::nullopt;
    }

    D3DKMT_ADAPTERADDRESS address{};
    D3DKMT_QUERYADAPTERINFO query{};
    query.hAdapter = open.hAdapter;
    query.Type = KMTQAITYPE_ADAPTERADDRESS;
    query.pPrivateDriverData = &address;
    query.PrivateDriverDataSize = sizeof(address);
    status = D3DKMTQueryAdapterInfo(&query);
    D3DKMT_CLOSEADAPTER close{open.hAdapter};
    const auto closed = D3DKMTCloseAdapter(&close);
    if (status < 0 || closed < 0) {
        gpu.memory.warnings.push_back({status < 0 ? "D3DKMT adapter address" : "D3DKMTCloseAdapter",
            MemoryErrorDomain::ntstatus, static_cast<std::uint32_t>(status < 0 ? status : closed)});
        return std::nullopt;
    }
    return Address{address.BusNumber, address.DeviceNumber, address.FunctionNumber};
}

std::optional<Address> pci_address(const Pci& pci) {
    // The function number is only present in the printable PCI ID.
    const auto end = std::find(std::begin(pci.id), std::end(pci.id), '\0');
    if (end == std::end(pci.id)) return std::nullopt;
    const std::string_view id(pci.id, end);
    const auto dot = id.rfind('.');
    if (pci.bus > 255 || pci.device > 31 || dot == id.npos || dot + 2 != id.size() ||
        id.back() < '0' || id.back() > '7') {
        return std::nullopt;
    }
    return Address{pci.bus, pci.device, static_cast<unsigned>(id.back() - '0')};
}

struct NvmlSession {
    const Api& api;
    Status& result;
    NvmlSession(const Api& functions, Status& status) : api(functions), result(status) {}
    NvmlSession(const NvmlSession&) = delete;
    NvmlSession& operator=(const NvmlSession&) = delete;
    ~NvmlSession() { result = api.shutdown(); }
};

struct Library {
    HMODULE module;
    explicit Library(HMODULE handle) : module(handle) {}
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() { if (module) FreeLibrary(module); }
    DWORD release() {
        const auto owned = module;
        module = nullptr;
        return FreeLibrary(owned) ? ERROR_SUCCESS : GetLastError();
    }
};

} // namespace

static void read_devices(std::span<GpuInfo> adapters, const Api& api, AddressLookup lookup) {
    const auto failed = [&](const char* name, Status status) {
        if (status == 0) return false;
        warn_all(adapters, {name, MemoryErrorDomain::nvml, static_cast<std::uint32_t>(status)});
        return true;
    };
    unsigned count = 0;
    if (failed("nvmlDeviceGetCount_v2", api.count(&count))) return;
    struct Entry {
        Device device;
        Address address;
        unsigned product;
    };
    std::vector<Entry> devices;
    // D3DKMT doesn't expose a PCI domain. Require a unique address across
    // all domains and a complete NVML inventory before trusting a match.
    for (unsigned i = 0; i < count; ++i) {
        Device device{};
        Pci pci{};
        if (failed("nvmlDeviceGetHandleByIndex_v2", api.handle(i, &device)) ||
            failed("nvmlDeviceGetPciInfo_v3", api.pci(device, &pci))) return;
        const auto address = pci_address(pci);
        if (!address) {
            warn_all(adapters, {"Invalid NVML PCI address", MemoryErrorDomain::validation, 0});
            return;
        }
        devices.push_back({device, *address, pci.product});
    }

    std::vector<std::optional<Address>> addresses;
    for (auto& gpu : adapters) {
        addresses.push_back(eligible(gpu) ? lookup(gpu) : std::nullopt);
    }
    for (std::size_t i = 0; i < adapters.size(); ++i) {
        auto& gpu = adapters[i];
        if (!addresses[i]) continue;
        const auto matches = [&](const Entry& entry) { return entry.address == *addresses[i]; };
        const auto found = std::find_if(devices.begin(), devices.end(), matches);
        if (found == devices.end() || found->product != ((gpu.device_id << 16) | gpu.vendor_id) ||
            std::count_if(devices.begin(), devices.end(), matches) != 1 ||
            std::count(addresses.begin(), addresses.end(), addresses[i]) != 1) {
            gpu.memory.warnings.push_back({"No unique NVML PCI match", MemoryErrorDomain::validation, 0});
            continue;
        }
        auto& t = gpu.telemetry;
        unsigned value{};
        if (api.power_limit && api.power_limit(found->device, &value) == 0 && value)
            t.enforced_mw = value;
        if (api.draw && api.draw(found->device, &value) == 0) t.draw_mw = value;
        if (api.clock && api.clock(found->device, 0, &value) == 0) t.graphics_mhz = value;
        if (api.clock && api.clock(found->device, 2, &value) == 0) t.memory_mhz = value;
        if (api.temperature && api.temperature(found->device, 0, &value) == 0 && value < 200)
            t.temperature_deci_c = value * 10;
        DeviceMemory memory{};
        const auto status = api.memory(found->device, &memory);
        if (status != 0) {
            gpu.memory.warnings.push_back({"nvmlDeviceGetMemoryInfo", MemoryErrorDomain::nvml,
                                           static_cast<std::uint32_t>(status)});
        } else if (memory.total_bytes == 0 || memory.used_bytes > memory.total_bytes ||
                   memory.free_bytes != memory.total_bytes - memory.used_bytes) {
            gpu.memory.warnings.push_back({"Inconsistent NVML memory", MemoryErrorDomain::validation, 0});
        } else {
            gpu.memory.nvml = memory;
        }
    }
}

void collect(std::span<GpuInfo> adapters, const Api& api, AddressLookup lookup) {
    const Status init = api.init();
    if (init != 0) {
        warn_all(adapters, {"nvmlInit_v2", MemoryErrorDomain::nvml, static_cast<std::uint32_t>(init)});
        return;
    }
    Status shutdown = 0;
    {
        NvmlSession session{api, shutdown};
        read_devices(adapters, api, lookup);
    }
    if (shutdown != 0) {
        warn_all(adapters, {"nvmlShutdown", MemoryErrorDomain::nvml,
                            static_cast<std::uint32_t>(shutdown)});
    }
}

void load(std::span<GpuInfo> adapters, decltype(&LoadLibraryExW) loader) {
    for (auto& gpu : adapters) gpu.memory.nvml.reset();
    if (std::none_of(adapters.begin(), adapters.end(), eligible)) return;
    Library library{loader(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    if (!library.module) {
        const auto error = GetLastError();
        warn_all(adapters, {"LoadLibraryExW(nvml.dll)", MemoryErrorDomain::win32, error});
        return;
    }
    Api api{};
    const auto resolve = [&]<class Function>(const char* name, Function& function) {
        const auto address = GetProcAddress(library.module, name);
        if (!address) {
            const auto error = GetLastError();
            warn_all(adapters, {name, MemoryErrorDomain::win32, error});
            return false;
        }
        function = std::bit_cast<Function>(address);
        return true;
    };
    if (resolve("nvmlInit_v2", api.init) &&
        resolve("nvmlShutdown", api.shutdown) &&
        resolve("nvmlDeviceGetCount_v2", api.count) &&
        resolve("nvmlDeviceGetHandleByIndex_v2", api.handle) &&
        resolve("nvmlDeviceGetPciInfo_v3", api.pci) &&
        resolve("nvmlDeviceGetMemoryInfo", api.memory)) {
        const auto optional = [&]<class Function>(const char* name, Function& function) {
            function = std::bit_cast<Function>(GetProcAddress(library.module, name));
        };
        optional("nvmlDeviceGetEnforcedPowerLimit", api.power_limit);
        optional("nvmlDeviceGetPowerUsage", api.draw);
        optional("nvmlDeviceGetClockInfo", api.clock);
        optional("nvmlDeviceGetTemperature", api.temperature);
        collect(adapters, api, windows_address);
    }
    if (const auto error = library.release()) {
        warn_all(adapters, {"FreeLibrary(nvml.dll)", MemoryErrorDomain::win32, error});
    }
}

} // namespace nvml

void probe_nvml(std::span<GpuInfo> adapters) {
    nvml::load(adapters, LoadLibraryExW);
}
