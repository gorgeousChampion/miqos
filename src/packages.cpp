#include "packages.hpp"
#include <algorithm>
#define NOMINMAX
#include <windows.h>

namespace miqos::planning {
namespace {
struct Digest { const wchar_t* name; std::string_view hash; };
constexpr Digest manifest[]{
#include "engine_hashes.inc"
};

consteval Asset asset(const wchar_t* name, Bytes bytes, Module role = Module::dependency) {
    for (const auto& entry : manifest)
        if (entry.name == std::wstring_view(name) && entry.hash.size() == 64)
            return {name, bytes, entry.hash, role};
    throw "Missing b13361 asset digest";
}

constexpr Asset common[]{
    asset(L"libomp.dll", 856064),
    asset(L"ggml-base.dll", 888832, Module::base),
    asset(L"ggml.dll", 78848, Module::registry),
    asset(L"ggml-cpu-haswell.dll", 1537024, Module::cpu)};
constexpr auto llama = asset(L"llama.dll", 4456960, Module::engine);
constexpr Asset cpu[]{common[0], common[1], common[2], common[3], llama};
constexpr Asset vk[]{common[0], common[1], common[2], common[3],
    asset(L"ggml-vulkan.dll", 7783424, Module::accelerator), llama};
constexpr Asset cuda[]{common[0], common[1], common[2], common[3],
    asset(L"cudart64_12.dll", 553984), asset(L"cublasLt64_12.dll", 473551360),
    asset(L"cublas64_12.dll", 100033536), asset(L"ggml-cuda.dll", 793328640, Module::accelerator), llama};
constexpr Asset standard_zip[]{asset(L"llama-b13361-bin-win-vulkan-x64.zip", 30597316)};
constexpr Asset cuda_zip[]{asset(L"llama-b13361-bin-win-cuda-12.4-x64.zip", 388152498),
    asset(L"cudart-llama-bin-win-cuda-12.4-x64.zip", 391443627)};
constexpr auto terms = "llama.cpp MIT, LLVM OpenMP notices. Review redistribution before shipping.";
constexpr Package catalog[]{
    {Target::cpu, "llama.cpp CPU", "b13361", "Windows x64 AVX2/FMA, UCRT and CPU backend score",
     terms, L"engine-b13361", standard_zip, cpu, true, true, false, false,
     "Stories CPU (008, 022), static OLMoE (019)."},
    {Target::vulkan, "llama.cpp Vulkan", "b13361",
     "Windows x64 AVX2/FMA, discrete Vulkan 1.2+, compute queue, 16-bit storage and PCI match",
     terms, L"engine-b13361", standard_zip, vk, false, false, false, false,
     "Stories and Qwen on RTX 4060 Laptop (008). AMD and Intel execution unvalidated."},
    {Target::cuda, "llama.cpp CUDA", "b13361",
     "Windows x64 AVX2/FMA, discrete NVIDIA GPU, compatible CUDA 12.4 driver and PCI match",
     "llama.cpp MIT, LLVM OpenMP notices and NVIDIA CUDA EULA. Review redistribution before shipping.",
     L"engine-b13361-cuda", cuda_zip, cuda, true, true, true, true,
     "Qwen and static OLMoE on RTX 4060 Laptop (017, 019, 022). No desktop validation."}
};
} // namespace

Bytes Package::download() const {
    Bytes total{};
    for (auto& a : archives) total += a.bytes;
    return total;
}
Bytes Package::installed() const {
    Bytes total{};
    for (auto& a : modules) total += a.bytes;
    return total;
}
std::span<const Package> packages() { return catalog; }
const Package* package(Target target) {
    for (const auto& p : catalog) if (p.target == target) return &p;
    return nullptr;
}

bool unique_device(const GpuProfile& hw, const GpuInfo& gpu) {
    if (!hw.discovery_complete || gpu.kind != GpuKind::discrete ||
        gpu.physical_adapter_count != 1u || gpu.pci_address.empty()) return false;
    return std::count_if(hw.adapters.begin(), hw.adapters.end(), [&](const auto& other) {
        return other.adapter_luid == gpu.adapter_luid || other.pci_address == gpu.pci_address;
    }) == 1;
}

std::vector<Acceleration> cuda_candidates(const GpuProfile& hw, bool driver_present) {
    std::vector<Acceleration> result;
    if (driver_present) for (const auto& gpu : hw.adapters) {
        if (gpu.vendor_id != 0x10de || !unique_device(hw, gpu)) continue;
        result.push_back({gpu.adapter_luid, gpu.vendor_id, Target::cuda, Support::experimental,
                          "NVIDIA adapter and system driver file detected. Worker must confirm device and kernels", {}});
    }
    return result;
}

Installation inspect_package(const Package& p, const std::filesystem::path& dir) {
    // Cheap, advisory only. Even a size match must pass locked worker hashes.
    for (const auto& a : p.modules) {
        WIN32_FILE_ATTRIBUTE_DATA info{};
        if (!GetFileAttributesExW((dir / a.name).c_str(), GetFileExInfoStandard, &info)) {
            const auto error = GetLastError();
            const bool absent = error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
            return {absent ? Presence::missing : Presence::invalid, dir,
                std::filesystem::path(a.name).string() + " unavailable (Win32 " + std::to_string(error) + ")"};
        }
        if ((info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) ||
            info.nFileSizeHigh || info.nFileSizeLow != a.bytes)
            return {Presence::invalid, dir, std::filesystem::path(a.name).string() + " unsafe or wrong size"};
    }
    return {Presence::present, dir, "Required files present. SHA-256 pending worker verification."};
}
} // namespace miqos::planning
