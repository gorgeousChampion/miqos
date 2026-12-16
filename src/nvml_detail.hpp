#pragma once

#include "gpu_nvml.hpp"

#include <windows.h>
#include <cstddef>

namespace nvml {

// Minimal Windows C ABI for the named NVML entry points. No SDK or import
// library is needed by consumers. PCI v3 and memory v1 have fixed layouts.
struct Handle;
using Device = Handle*;
using Status = int;
struct Pci {
    char legacy_id[16];
    unsigned domain, bus, device, product, subsystem;
    char id[32];
};
static_assert(sizeof(Pci) == 68 && offsetof(Pci, id) == 36);
static_assert(sizeof(DeviceMemory) == 24 && offsetof(DeviceMemory, free_bytes) == 8);

struct Api {
    Status (*init)();
    Status (*shutdown)();
    Status (*count)(unsigned*);
    Status (*handle)(unsigned, Device*);
    Status (*pci)(Device, Pci*);
    Status (*memory)(Device, DeviceMemory*);
    Status (*power_limit)(Device, unsigned*) = nullptr;
    Status (*draw)(Device, unsigned*) = nullptr;
    Status (*clock)(Device, unsigned, unsigned*) = nullptr;
    Status (*temperature)(Device, unsigned, unsigned*) = nullptr;
};

struct Address {
    unsigned bus, device, function;
    bool operator==(const Address&) const = default;
};

using AddressLookup = std::optional<Address> (*)(GpuInfo&);
void collect(std::span<GpuInfo> adapters, const Api& api, AddressLookup lookup);
void load(std::span<GpuInfo> adapters, decltype(&LoadLibraryExW) loader);

} // namespace nvml
