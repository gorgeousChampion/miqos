#include "gpu.hpp"

#include <windows.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <utility>

using Microsoft::WRL::ComPtr;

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

// Enumerate hardware graphics adapters.
GpuProfile detect_gpus() {
    GpuProfile profile{};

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

        profile.adapters.push_back(std::move(gpu));
    }

    return profile;
}