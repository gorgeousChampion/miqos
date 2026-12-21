#pragma once
#include "recommend.hpp"

namespace miqos::planning {

// Package schema 1. Static data only. Discovery never grants permission to load.
enum class Module { dependency, base, registry, cpu, accelerator, engine };
struct Asset {
    const wchar_t* name;
    Bytes bytes;
    std::string_view sha256;
    Module role;
};

struct Package {
    static constexpr Count schema = 1;
    Target target;
    std::string_view id, revision, requirement, terms;
    const wchar_t* folder;
    std::span<const Asset> archives, modules; // modules in verified load order
    bool static_moe, mapping, pageable, flash;
    std::string_view evidence;
    [[nodiscard]] Bytes download() const;
    [[nodiscard]] Bytes installed() const;
};
[[nodiscard]] std::span<const Package> packages();
[[nodiscard]] const Package* package(Target target);

// Discovery evidence only. Neither a driver file nor Vulkan enumeration
// attests to successful kernel execution.
[[nodiscard]] bool unique_device(const GpuProfile&, const GpuInfo&);
[[nodiscard]] std::vector<Acceleration> cuda_candidates(const GpuProfile&, bool driver_present);

enum class Presence { missing, invalid, present };
struct Installation {
    Presence state = Presence::missing;
    std::filesystem::path directory;
    std::string reason;
};
[[nodiscard]] Installation inspect_package(const Package&, const std::filesystem::path&);
} // namespace miqos::planning
