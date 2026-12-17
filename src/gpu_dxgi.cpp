#include "gpu.hpp"
#include "gpu_nvml.hpp"

#include <windows.h>
#include <dxgi1_4.h>
#include <dxcore.h>
#include <d3dkmthk.h>
#include <cstdio>
#include <wrl/client.h>

#include <utility>

using Microsoft::WRL::ComPtr;

static void read_performance(GpuInfo& gpu, LUID luid) {
    if (gpu.physical_adapter_count != 1u) return;
    D3DKMT_OPENADAPTERFROMLUID open{};
    open.AdapterLuid = luid;
    if (D3DKMTOpenAdapterFromLuid(&open) < 0) return;
    const auto read = [&](KMTQUERYADAPTERINFOTYPE type, auto& value) {
        D3DKMT_QUERYADAPTERINFO query{};
        query.hAdapter = open.hAdapter;
        query.Type = type;
        query.pPrivateDriverData = &value;
        query.PrivateDriverDataSize = sizeof(value);
        return D3DKMTQueryAdapterInfo(&query) >= 0;
    };
    D3DKMT_ADAPTER_PERFDATACAPS caps{};
    D3DKMT_ADAPTER_PERFDATA perf{};
    D3DKMT_ADAPTERADDRESS address{};
    auto& t = gpu.telemetry;
    if (read(KMTQAITYPE_ADAPTERPERFDATA_CAPS, caps) && caps.MaxMemoryBandwidth)
        t.max_bandwidth_bps = caps.MaxMemoryBandwidth;
    if (read(KMTQAITYPE_ADAPTERPERFDATA, perf)) {
        if (perf.MemoryFrequency >= 1000000 && perf.MemoryFrequency < 100000000000ULL)
            t.memory_mhz = static_cast<unsigned>(perf.MemoryFrequency / 1000000);
        if (perf.Temperature && perf.Temperature < 2000) t.temperature_deci_c = perf.Temperature;
    }
    const bool pci = read(KMTQAITYPE_ADAPTERADDRESS, address);
    D3DKMT_CLOSEADAPTER close{open.hAdapter};
    D3DKMTCloseAdapter(&close);
    if (pci && address.BusNumber <= 255 && address.DeviceNumber <= 31 && address.FunctionNumber <= 7) {
        char text[16]{};
        std::snprintf(text, sizeof(text), "%02x:%02x.%x", address.BusNumber, address.DeviceNumber, address.FunctionNumber);
        gpu.pci_address = text;
    }
}

// Convert a Windows adapter description to UTF-8.
static bool convert_adapter_name(
    const DXGI_ADAPTER_DESC1& desc,
    std::string& name
) {
    int length = 0;

    while (
        length < static_cast<int>(_countof(desc.Description)) &&
        desc.Description[length] != L'\0'
    ) {
        ++length;
    }

    if (length == 0) {
        return false;
    }

    const int required = WideCharToMultiByte(
        CP_UTF8,
        WC_ERR_INVALID_CHARS,
        desc.Description,
        length,
        nullptr,
        0,
        nullptr,
        nullptr
    );

    if (required <= 0) {
        return false;
    }

    name.resize(static_cast<std::size_t>(required));

    const int written = WideCharToMultiByte(
        CP_UTF8,
        WC_ERR_INVALID_CHARS,
        desc.Description,
        length,
        name.data(),
        required,
        nullptr,
        nullptr
    );

    return written == required;
}

// Convert the Windows LUID into a 64-bit identifier.
static std::uint64_t convert_luid(const LUID& luid) {
    const auto high =
        static_cast<std::uint32_t>(luid.HighPart);

    return
        (static_cast<std::uint64_t>(high) << 32) |
        static_cast<std::uint64_t>(luid.LowPart);
}

static bool query_ok(GpuInfo& gpu, const char* operation, HRESULT hr) {
    if (SUCCEEDED(hr)) {
        return true;
    }
    gpu.memory.warnings.push_back({
        operation, MemoryErrorDomain::hresult, static_cast<std::uint32_t>(hr)
    });
    return false;
}

static void read_process_budgets(GpuInfo& gpu, const ComPtr<IDXGIAdapter1>& adapter) {
    ComPtr<IDXGIAdapter3> budget;
    if (!query_ok(gpu, "IDXGIAdapter3", adapter.As(&budget))) {
        return;
    }
    const auto read = [&](DXGI_MEMORY_SEGMENT_GROUP group, const char* label,
                          std::optional<ProcessSegment>& dest) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (!dest && query_ok(gpu, label, budget->QueryVideoMemoryInfo(0, group, &info))) {
            dest = ProcessSegment{info.Budget, info.CurrentUsage};
        }
    };
    read(DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "DXGI local", gpu.memory.local);
    read(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, "DXGI non-local", gpu.memory.non_local);
}

static void read_adapter_usage(GpuInfo& gpu, IDXCoreAdapterFactory& factory,
                               const LUID& luid, GpuProbe probe) {
    ComPtr<IDXCoreAdapter> adapter;
    if (!query_ok(gpu, "DXCore adapter lookup",
                  factory.GetAdapterByLuid(luid, adapter.GetAddressOf()))) {
        return;
    }
    bool integrated = false;
    if (query_ok(gpu, "DXCore IsIntegrated",
                 adapter->GetProperty(DXCoreAdapterProperty::IsIntegrated, &integrated))) {
        gpu.kind = integrated ? GpuKind::integrated : GpuKind::discrete;
    }
    std::uint32_t count = 0;
    if (query_ok(gpu, "DXCore PhysicalAdapterCount",
                 adapter->GetProperty(DXCoreAdapterProperty::PhysicalAdapterCount, &count))) {
        gpu.physical_adapter_count = count;
    }
    if (probe != GpuProbe::passive) {
        std::uint64_t driver{};
        if (SUCCEEDED(adapter->GetProperty(DXCoreAdapterProperty::DriverVersion, &driver)) && driver)
            gpu.driver_version = driver;
        bool detachable{};
        if (SUCCEEDED(adapter->GetProperty(DXCoreAdapterProperty::IsDetachable, &detachable)))
            gpu.detachable = detachable;
        read_performance(gpu, luid);
        const auto segment = [&](DXCoreSegmentGroup group, const char* label,
                                 std::optional<ProcessSegment>& dest) {
            const DXCoreAdapterMemoryBudgetNodeSegmentGroup node{0, group};
            DXCoreAdapterMemoryBudget info{};
            if (query_ok(gpu, label, adapter->QueryState(
                    DXCoreAdapterState::AdapterMemoryBudget, &node, &info))) {
                dest = ProcessSegment{info.budget, info.currentUsage};
            }
        };
        segment(DXCoreSegmentGroup::Local, "DXCore local", gpu.memory.local);
        segment(DXCoreSegmentGroup::NonLocal, "DXCore non-local", gpu.memory.non_local);
    }
    const auto read = [&](DXCoreMemoryType type, const char* label,
                          std::optional<AdapterUsage>& dest) {
        const DXCoreMemoryQueryInput input{0, type};
        DXCoreMemoryUsage usage{};
        if (query_ok(gpu, label, adapter->QueryState(
                DXCoreAdapterState::AdapterMemoryUsageBytes, &input, &usage))) {
            dest = AdapterUsage{usage.committed, usage.resident};
        }
    };
    read(DXCoreMemoryType::Dedicated, "DXCore dedicated", gpu.memory.dedicated);
    read(DXCoreMemoryType::Shared, "DXCore shared", gpu.memory.shared);
}

// Enumerate hardware graphics adapters.
GpuProfile detect_gpus(GpuProbe probe) {
    GpuProfile profile{};
    profile.query_process_id = GetCurrentProcessId();

    ComPtr<IDXGIFactory1> factory;

    const HRESULT factory_result = CreateDXGIFactory1(
        IID_PPV_ARGS(factory.GetAddressOf())
    );

    if (FAILED(factory_result)) {
        profile.errors.push_back({
            "Failed to create DXGI factory",
            static_cast<std::uint32_t>(factory_result)
        });

        return profile;
    }

    ComPtr<IDXCoreAdapterFactory> core;
    const HRESULT core_result = DXCoreCreateAdapterFactory(core.GetAddressOf());

    for (UINT index = 0; ; ++index) {
        ComPtr<IDXGIAdapter1> adapter;

        const HRESULT enum_result = factory->EnumAdapters1(
            index,
            adapter.GetAddressOf()
        );

        if (enum_result == DXGI_ERROR_NOT_FOUND) {
            profile.discovery_complete =
                profile.errors.empty();

            break;
        }

        if (FAILED(enum_result)) {
            profile.errors.push_back({
                "Failed to enumerate DXGI adapter",
                static_cast<std::uint32_t>(enum_result)
            });

            break;
        }

        DXGI_ADAPTER_DESC1 desc{};

        const HRESULT desc_result = adapter->GetDesc1(&desc);

        if (FAILED(desc_result)) {
            profile.errors.push_back({
                "Failed to retrieve adapter description",
                static_cast<std::uint32_t>(desc_result)
            });

            continue;
        }

        // Ignore software-rendering adapters.
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) {
            continue;
        }

        GpuInfo gpu{};

        if (!convert_adapter_name(desc, gpu.model)) {
            gpu.model = "Unknown GPU";

            profile.errors.push_back({
                "Failed to convert adapter name",
                0
            });
        }

        gpu.vendor_id = desc.VendorId;
        gpu.device_id = desc.DeviceId;

        gpu.adapter_luid = convert_luid(desc.AdapterLuid);

        gpu.dedicated_video_bytes =
            desc.DedicatedVideoMemory;

        gpu.dedicated_system_bytes =
            desc.DedicatedSystemMemory;

        gpu.shared_system_bytes =
            desc.SharedSystemMemory;

        if (query_ok(gpu, "DXCore factory", core_result)) {
            read_adapter_usage(gpu, *core.Get(), desc.AdapterLuid, probe);
        }
        if (probe != GpuProbe::passive && (!gpu.memory.local || !gpu.memory.non_local)) {
            read_process_budgets(gpu, adapter);
        }
        profile.adapters.push_back(std::move(gpu));
    }

    if (probe == GpuProbe::include_nvml) {
        probe_nvml(profile.adapters);
    }
    return profile;
}
