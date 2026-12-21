#pragma once

#include "budget.hpp"
#include "cache.hpp"
#include "gguf.hpp"

#include <compare>
#include <functional>
#include <span>

namespace miqos::planning {

using Bytes = std::uint64_t;
using Count = std::uint32_t;
enum class Task { chat, math, code, summary, completion };
inline constexpr std::string_view stories_digest =
    "6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04";
enum class Priority { balanced, quality, speed };
enum class Support { unknown, unsupported, experimental, validated };
enum class Target { cpu, vulkan, cuda, external };

struct Request {
    Task task = Task::chat;
    Priority priority = Priority::balanced;
    ResourcePolicy limits;
    Count context = 2048, preferred_context = 0, sequences = 1;
    Count reserve_cores = 0, min_weight_bits = 0;
    bool advanced = false, validated_only = false, require_gpu = false;
    // Supplied by a trusted caller for evidence matching, never by a GGUF.
    std::string machine_revision, workload_revision;
    Count max_gpu_blocks = 256;
    std::optional<Count> exact_gpu_blocks, exact_cpu_expert_blocks;
    std::optional<Bytes> commit_limit; // execution also covers WDDM backing
    bool auto_cache{}; // explicit consent for experimental compression
    std::optional<Cache> fixed_cache;
    bool experimental_moe{}; // opt in to static placement search only
    [[nodiscard]] bool permits(Cache id) const {
        if (fixed_cache && id != *fixed_cache) return false;
        if (id == Cache::f16) return true;
        if (priority == Priority::quality || validated_only) return false;
        return fixed_cache || (auto_cache && id != Cache::bf16 && id != Cache::q4) || (advanced && id == Cache::q8_f16);
    }
};

struct Model {
    std::string id;
    gguf::Inspection info;
    std::string revision;
    Bytes download_bytes = 0; // local inventory
};

struct Feature {
    std::string build, technique, cache, architecture;
    auto operator<=>(const Feature&) const = default;
};

struct Acceleration {
    Bytes luid;
    Count vendor;
    Target target;
    Support status;
    std::string evidence;
    // Only techniques independently identified for this adapter and build.
    std::vector<Feature> techniques;
};

struct Technique {
    Cache pair;
    Support status = Support::unknown;
    std::string_view architecture{}; // optional static restriction for a technique
};

struct Backend {
    std::string id, revision, dependency;
    Target target = Target::cpu;
    std::optional<Count> vendor;
    Support status = Support::unknown;
    // Standard GGUF profile. Missing overhead disables the profile.
    std::optional<Bytes> host_overhead, device_overhead, shared_staging;
    std::vector<std::string> architectures, encodings;
    std::vector<Technique> techniques;
    bool partial = false, host_experts = false;
    bool requires_avx2_fma = true;
    std::vector<std::string> tokenizers;
    std::optional<Bytes> dependency_download;
    bool tune_batch{}, tune_flash{}, tune_loading{};
    bool research_only{}; // never recommend or execute

};

struct Footprint {
    Bytes host_weights{}, device_weights{}, host_cache{}, device_cache{};
    Bytes host_buffers{}, device_buffers{}, host_engine{}, device_engine{}, non_local{};
    // Included in buffers, shown separately for allocation checks.
    Bytes host_rotation{}, device_rotation{}, rotation_tables{};
    [[nodiscard]] std::optional<MemoryRequest> allocation(std::optional<Bytes> luid) const;
};

// Exact identity for future calibration. Distinct model packs, drivers,
// builds, prompts, placements or cache policies must never share a timing.
struct OperatingPoint {
    Platform host{}, gpu{};
    std::optional<bool> ac;
    std::optional<Count> cpu_max_mhz, cpu_limit_mhz, gpu_limit_mw;
    std::optional<Bytes> gpu_max_bandwidth_bps;
    auto operator<=>(const OperatingPoint&) const = default;
};

struct Key {
    std::string model_revision, backend, build, machine_revision, workload_revision;
    std::string technique, cache;
    Task task{};
    Count context{}, sequences{}, threads{}, layers{}, gpu_layers{}, cpu_expert_layers{};
    std::optional<Bytes> luid;
    bool cache_on_device{}, output_on_device{};
    OperatingPoint power;
    auto operator<=>(const Key&) const = default;
};

struct Calibration {
    Key key;
    Count trials{};
    Bytes median_first_token_us{}, median_completion_us{};
    MemoryRequest peak{};
    std::string source;
};

// A separately verified external pack can have its own layout and cost
// model. All requirements are specific to this exact workload and build.
struct ExternalProfile {
    Key key;
    std::string model, architecture, quantization, evidence;
    Count bits{};
    Bytes parameters{};
    std::optional<Bytes> download;
    std::optional<Footprint> footprint;
    Support status = Support::unknown;
    bool license_reviewed = false, advanced = false, moe = false, quality_reviewed = false;
};

struct Registry {
    std::vector<Backend> backends;
    std::vector<ExternalProfile> external;
    std::vector<Calibration> calibration;
};
[[nodiscard]] Registry default_registry();
// Windows-only discovery, called only for a requested GPU plan.
[[nodiscard]] std::vector<Acceleration> probe_vulkan(const GpuProfile& adapters);

// Resident payload, logical per-token traffic and alternative backing scenarios.
// The mapping scenario never discounts the physical memory allowance.
struct MoeCost {
    Bytes experts{}, selected{}, active_elements{};
    Bytes host_routed{}, device_routed{}, host_active{}, device_active{};
    Bytes host_elements{}, device_elements{}, transfer_bytes{};
    Count crossings{};
    Bytes attention_ops_per_position{};
    Bytes mapped_virtual{}, file_backed_host{}, pageable_weights{}, staging{};
    Bytes copy_commit{}, mapped_commit{}; // conservative incl. possible WDDM backing
};

// A future adapter binds these fixed patterns to verified CPU buffer handles
// and appends a null sentinel. No user-supplied expressions or library handles.
struct StaticPlacement {
    Count n_gpu_layers{};
    bool offload_kqv{}, no_host{};
    std::vector<std::string> cpu_patterns;
};

struct Plan {
    Key key;
    std::string model, architecture, quantization, device, dependency, evidence;
    Target target{};
    Support status = Support::unknown;
    Count weight_bits{};
    Bytes parameters{}, download_bytes{};
    std::optional<Bytes> file_bytes;
    std::optional<Bytes> dependency_download;
    Footprint costs;
    MemoryRequest allocation{};
    std::optional<Calibration> measured;
    bool moe = false, integrated = false, advanced = false;
    double cache_bytes_per_element{};
    std::optional<MoeCost> routing;
    double pressure{}; // largest fraction of an authorized pool consumed
};

[[nodiscard]] std::vector<std::string> expert_patterns(Count first, Count end);
[[nodiscard]] std::optional<StaticPlacement> static_placement(const Plan& plan);
[[nodiscard]] bool cuda_driver_present();

struct Rejection {
    std::string subject, reason;
    Support status = Support::unknown;
};
struct Report {
    std::vector<Plan> plans; // best feasible choice per model, build and adapter
    std::vector<Rejection> rejected;
    Bytes evaluated{}, feasible{};
};

[[nodiscard]] Report recommend(const HardwareProfile& hardware, std::span<const Model> models,
                               const Request& request, const Registry& registry,
                               std::span<const Acceleration> acceleration = {},
                               const std::function<void(const Plan&)>& visit = {});
[[nodiscard]] std::string explain(const Plan& plan, const Request& request, bool technical, bool optimized = false);

} // namespace miqos::planning
