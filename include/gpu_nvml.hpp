#pragma once

#include "gpu.hpp"

#include <span>

// Enrich a fresh Windows snapshot. Vendor failures never remove Windows data.
void probe_nvml(std::span<GpuInfo> adapters);
