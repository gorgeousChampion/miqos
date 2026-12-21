#include "packages.hpp"
#include "planning_fixture.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>

namespace {
using namespace planning_fixture;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #expr); } while (false)

struct Case {
    HardwareProfile h = machine();
    std::vector<Model> models{model()};
    Request r = request();
    Registry registry = default_registry();
    std::vector<Acceleration> devices;
    Report run() const { return recommend(h, models, r, registry, devices); }
    Plan best() const {
        auto report = run();
        if (report.plans.empty()) {
            for (const auto& e : report.rejected) std::cerr << e.subject << " " << e.reason << '\n';
            throw std::runtime_error("no plan");
        }
        return report.plans.front();
    }
    void none() const {
        const auto report = run();
        CHECK(!report.rejected.empty() && report.plans.empty() && report.feasible == 0);
    }
};

void cpu_and_user_policy() {
    Case c;
    const auto p = c.best();
    CHECK(p.target == Target::cpu && !p.key.luid && p.key.threads == 7);
    CHECK(p.status == Support::experimental && !p.measured && !p.advanced);
    CHECK(p.costs.host_cache == 8 * mib && p.costs.host_weights == c.models[0].info.weight_bytes);
    CHECK(p.allocation.host_bytes > p.costs.host_weights + p.costs.host_cache);
    CHECK(p.allocation.local_bytes == 0 && p.allocation.non_local_bytes == 0);
    const auto plain = explain(p, c.r, false);
    CHECK(plain.find("Experimental") != std::string::npos && plain.find("0 MiB (already local)") != std::string::npos);
    CHECK(plain.find("Confidence low") != std::string::npos && plain.find("weights ") != std::string::npos);
    CHECK(explain(p, c.r, true).find("Estimated bytes") != std::string::npos);
    c.r.preferred_context = 10000;
    CHECK(c.best().key.context == 8192);
    c.r.limits.ram.cap_bytes = p.allocation.host_bytes + 10 * mib;
    CHECK(c.best().key.context == 4096);
    c.r.limits.ram.cap_bytes = p.allocation.host_bytes;
    CHECK(c.best().key.context == 2048);
    --c.r.limits.ram.cap_bytes;
    c.none();
    c.r.advanced = true;
    CHECK(c.best().costs.host_cache == 6422528); // Q8_0 keys, FP16 values
    c.r.sequences = 2;
    c.none();
    c.r = request();
    c.r.sequences = 2;
    c.r.context = 2049;
    CHECK(c.best().costs.host_cache == 18 * mib); // round to 2304 per sequence
    c.r.limits.responsiveness = Responsiveness::responsive;
    CHECK(c.best().key.threads == 6);
    c.h.cpu.physical_cores = 2;
    CHECK(c.best().key.threads == 1);
    c.h.cpu.physical_cores = 8;
    c.r.reserve_cores = 7;
    CHECK(c.best().key.threads == 1);
    c.r.reserve_cores = 8;
    c.none();
    c.r = request();
    c.r.limits.ram.cap_bytes = 0;
    c.none();
    c.r = request();
    c.r.limits.ram.reserve_bytes = 11000 * mib;
    c.none();
    c.r = request();
    c.r.validated_only = true;
    c.none();
    c.r = request();
    c.r.require_gpu = true;
    c.none();
    c.r = request();
    c.r.context = 8193;
    c.none();
    c.r.context = 4096;
    c.r.preferred_context = 2048;
    c.none();
    c.r = request();
    c.r.sequences = 65;
    c.none();
    c.r = request();
    c.h.cpu.features.avx2 = false;
    c.none();
    c.registry.backends[0].requires_avx2_fma = false;
    CHECK(c.best().target == Target::cpu);
}

void compatibility() {
    Case c;
    const auto original = c.models.front();
    auto& m = c.models.front().info;
    const auto no = [&](auto change) {
        change();
        c.none();
        c.models.front() = original;
    };
    no([&]{m.architecture = "unknown";});
    no([&]{m.name = "notinstruct";});
    no([&]{m.license.clear();});
    no([&]{m.split = gguf::Split{0, 2, {}};});
    no([&]{m.artifact_type = "adapter";});
    no([&]{m.file_type = 900;});
    no([&]{m.tokenizer.clear();});
    no([&]{m.tokenizer = "unknown";});
    no([&]{m.vocabulary = 255;});
    no([&]{m.attention.kv_heads = 3;});
    no([&]{m.feed_forward.reset();});
    no([&]{m.attention.context.reset();});
    no([&]{m.fp16_kv_bytes_per_token.reset();});
    no([&]{m.quantization_version.reset();});
    no([&]{m.tensors.back().encoding = "Q9_bad";});
    no([&]{m.tensors.back().name = "blk.4.ffn_up.weight";});
    no([&]{m.tensors.back().dimensions[0] = 1;});
    no([&]{m.tensors.pop_back();});
    no([&]{m.data_offset = std::numeric_limits<Bytes>::max();});
    no([&]{m.tensors.back().bytes = std::numeric_limits<Bytes>::max();});
    c.r.task = Task::math;
    c.none();
    m.name = "Math Chat";
    CHECK(c.best().key.task == Task::math);
    c.r.task = Task::code;
    c.none();
    m.name = "Coder";
    m.finetune = "Instruct";
    CHECK(c.best().key.task == Task::code);
    c.r.task = Task::summary;
    c.none();
    m.name = "General";
    CHECK(c.best().key.task == Task::summary);
    c.registry.backends[0].host_overhead.reset();
    c.none();
    c.registry = default_registry();
    c.registry.backends[0].techniques[0].status = Support::unknown;
    c.none();
    c.registry = default_registry();
    c.registry.backends[0].status = Support::unsupported;
    c.none();
}

void placement() {
    Case c;
    c.devices.push_back(add_gpu(c.h));
    c.r.require_gpu = true;
    auto& cap = c.r.limits.gpu.cap_bytes;
    const auto full = c.best();
    CHECK(full.key.gpu_layers == 4 && full.key.cache_on_device);
    c.h.gpu.adapters[0].telemetry.enforced_mw = 80000;
    const auto mobile = c.best();
    c.h.gpu.adapters[0].telemetry.enforced_mw = 115000;
    CHECK(mobile.key != c.best().key && mobile.key != full.key);
    CHECK(full.costs.host_weights == c.models[0].info.tensors[0].bytes);
    CHECK(full.costs.host_weights + full.costs.device_weights == c.models[0].info.weight_bytes);
    CHECK(full.costs.device_cache == 8 * mib && full.allocation.non_local_bytes == 128 * mib);
    cap = full.allocation.local_bytes + full.allocation.non_local_bytes - full.costs.device_cache;
    const auto host_cache = c.best();
    CHECK(!host_cache.key.cache_on_device && host_cache.key.gpu_layers == 4);
    CHECK(host_cache.costs.host_cache == 8 * mib);
    --cap;
    const auto partial = c.best();
    CHECK(partial.key.gpu_layers == 3 && partial.key.output_on_device && !partial.key.cache_on_device);
    Bytes expected = 0;
    for (const auto& t : c.models[0].info.tensors)
        if (t.name.starts_with("output") ||
            (t.name.starts_with("blk.") && !t.name.starts_with("blk.0."))) expected += t.bytes;
    CHECK(partial.costs.device_weights == expected);
    c.registry.backends[1].partial = false;
    c.none();
    c.registry = default_registry();
    cap = 8192 * mib;
    c.models[0] = model(false, true);
    const auto tied = c.best();
    CHECK(tied.costs.device_weights == c.models[0].info.weight_bytes);
    CHECK(tied.costs.host_weights == c.models[0].info.tensors[0].bytes);
    c.models[0] = model();
    c.r.limits.ram.cap_bytes = full.allocation.host_bytes + full.allocation.non_local_bytes - 1;
    c.none();
    c.r.limits.ram.cap_bytes = 8192 * mib;
    auto& memory = c.h.gpu.adapters.front().memory;
    memory.non_local.reset();
    c.none();
    memory.non_local = ProcessSegment{8192 * mib, 0};
    memory.local->usage_bytes = 8000 * mib;
    c.none();
    memory.local->usage_bytes = 0;
    CHECK(c.best().key.gpu_layers == 4);
    c.r.limits.gpu.reserve_bytes = 8000 * mib;
    c.none();
    c.r.limits.gpu.reserve_bytes = 0;
    cap = 0;
    c.none();
    c.r.require_gpu = false;
    CHECK(c.best().target == Target::cpu);
}

void mixed_adapters() {
    Case c;
    c.devices = {add_gpu(c.h, 0x8086, true), add_gpu(c.h, 0x1002), add_gpu(c.h)};
    c.r.require_gpu = true;
    auto report = c.run();
    CHECK(report.plans.size() == 3);
    for (const auto& p : report.plans) CHECK(budget_resources(c.h, c.r.limits).fits(p.allocation));
    c.devices[1].vendor = 0x10de;
    c.devices[2].status = Support::unknown;
    CHECK(c.run().plans.size() == 1);
    const auto integrated = c.best();
    CHECK(integrated.integrated && integrated.key.luid == 100 && !integrated.allocation.non_local_bytes);
    c.r.limits.ram.cap_bytes = integrated.allocation.local_bytes + integrated.allocation.host_bytes - 1;
    c.none();
    ++c.r.limits.ram.cap_bytes;
    CHECK(c.best().integrated);
    c.h.gpu.adapters.front().memory.shared.reset();
    c.none();
    c.devices[1].vendor = 0x1002;
    c.r.limits.ram.cap_bytes = 8192 * mib;
    CHECK(c.best().key.luid == 101);
    c.devices.push_back(c.devices[1]);
    c.none();
    c.devices.pop_back();
    c.h.gpu.discovery_complete = false;
    c.none();
    c.h.gpu.discovery_complete = true;
    c.devices.clear();
    c.none();
    c.r.require_gpu = false;
    CHECK(c.best().target == Target::cpu);
}

void package_metadata() {
    CHECK(packages().size() == 3 && !package(Target::external));
    const auto cpu = package(Target::cpu), vk = package(Target::vulkan), cu = package(Target::cuda);
    CHECK(cpu && vk && cu && cpu->download() == vk->download() && cu->download() == 779596125);
    CHECK(cpu->installed() == 7817728 && vk->installed() == cpu->installed() + 7783424);
    CHECK(cu->installed() == cpu->installed() + 100033536 + 473551360 + 553984 + 793328640);
    CHECK(!vk->static_moe && !vk->flash && !vk->mapping && !vk->pageable);
    CHECK(cu->static_moe && cu->flash && cu->mapping && cu->pageable && cpu->mapping && !cpu->pageable);
    for (const auto& b : default_registry().backends) {
        const auto p = package(b.target);
        if (!p) { CHECK(b.target == Target::external); continue; }
        CHECK(p->id == b.id && p->revision == b.revision && p->download() == b.dependency_download);
        CHECK(!p->terms.empty() && !p->evidence.empty() && p->modules.back().role == Module::engine);
        for (auto assets : {p->archives, p->modules})
            for (const auto& a : assets) CHECK(a.bytes && a.sha256.size() == 64);
    }
}

void cuda_capability() {
    Case c;
    c.r.require_gpu = true;
    auto nvidia = add_gpu(c.h);
    auto amd = add_gpu(c.h, 0x1002);
    auto& hw = c.h.gpu;
    hw.adapters[0].pci_address = "01:00.0";
    hw.adapters[1].pci_address = "02:00.0";
    CHECK(cuda_candidates(hw, false).empty());
    const auto detected = cuda_candidates(hw, true);
    CHECK(detected.size() == 1 && detected.front().luid == nvidia.luid &&
          detected.front().status == Support::experimental && detected.front().techniques.empty());
    hw.adapters[1].pci_address = "01:00.0";
    CHECK(cuda_candidates(hw, true).empty());
    hw.adapters[1].pci_address = "02:00.0";
    hw.discovery_complete = false;
    CHECK(cuda_candidates(hw, true).empty());
    hw.discovery_complete = true;
    nvidia.target = Target::cuda;
    amd.target = Target::cuda;
    c.devices.push_back(amd);
    c.none();
    c.devices.push_back(nvidia);
    const auto plans = c.run().plans;
    CHECK(plans.size() == 1 && plans[0].target == Target::cuda &&
          plans[0].key.luid == nvidia.luid && plans[0].key.gpu_layers == 4);
    const auto& full = plans.front();
    CHECK(full.allocation.non_local_bytes > 192 * mib);
    c.r.max_gpu_blocks = 2;
    CHECK(c.best().key.gpu_layers == 2);
    c.r.max_gpu_blocks = 256;
    c.r.limits.gpu.cap_bytes = full.allocation.local_bytes + full.allocation.non_local_bytes
        - full.costs.device_cache - 1;
    const auto reduced = c.best();
    CHECK(reduced.key.gpu_layers == 3 && reduced.key.output_on_device);
    CHECK(reduced.costs.host_weights > full.costs.host_weights && !reduced.key.cache_on_device);
    CHECK(budget_resources(c.h, c.r.limits).fits(reduced.allocation));
    c.h.gpu.adapters[0].memory.non_local->budget_bytes = reduced.allocation.non_local_bytes - 1;
    c.none();
    c.devices.pop_back();
    c.r.require_gpu = false;
    CHECK(c.best().target == Target::cpu);
}

// Optional real directory, synthetic resource snapshots. No model loading.
void qwen_placement(const char* path) {
    Case c;
    c.models.front().info = std::get<gguf::Inspection>(gguf::inspect(path));
    c.r.task = Task::math;
    c.r.context = 4096;
    c.r.require_gpu = true;
    c.h.cpu.physical_cores = 24;
    c.h.cpu.logical_processors = 32;
    c.devices.push_back(add_gpu(c.h));
    c.devices.back().target = Target::cuda;
    c.r.max_gpu_blocks = 20;
    const auto historical = c.best();
    // The b13361 direct logs at -ngl 21 show 3082.33 + 1378.12 MiB.
    CHECK(historical.key.gpu_layers == 20 && historical.key.output_on_device);
    CHECK(historical.costs.device_weights / mib == 3082 && historical.costs.host_weights / mib == 1378);
    CHECK(historical.costs.device_cache == 160 * mib && historical.costs.host_cache == 64 * mib);
    c.r.max_gpu_blocks = 256;
    const auto uncompressed = c.best();
    c.r.fixed_cache = Cache::q8_q4;
    c.none();
    c.devices.back().techniques.push_back({"b13361","Flash Attention","Q8_0 keys / Q4_0 values","qwen2"});
    c.none(); // wrong device
    c.h.gpu.adapters.front().device_id = 0x28e0;
    const auto compressed = c.best();
    CHECK(compressed.costs.device_cache == 91*mib && compressed.costs.device_rotation == 2293760);
    c.r.limits.gpu.cap_bytes = compressed.allocation.local_bytes + compressed.allocation.non_local_bytes;
    c.r.fixed_cache.reset();
    c.r.priority = Priority::speed;
    CHECK(!c.best().key.cache_on_device || c.best().key.gpu_layers < uncompressed.key.gpu_layers);
    c.r.auto_cache = true;
    CHECK(c.best().key.cache_on_device && c.best().key.gpu_layers == 28 && c.best().advanced);
    c.r.max_gpu_blocks = 27;
    c.r.fixed_cache = Cache::q8_q4;
    c.none(); // lower placement fallback cannot silently change pair
    c.r.fixed_cache.reset();
    c.r.auto_cache = false;
    c.r.priority = Priority::balanced;
    c.r.max_gpu_blocks = 256;
    c.r.limits.gpu.cap_bytes = 3500 * mib;
    const auto p = c.best();
    const auto& a = p.allocation;
    CHECK(p.key.gpu_layers < 20 && p.key.output_on_device);
    CHECK(a.local_bytes + a.non_local_bytes <= 3500 * mib);
    CHECK(a.host_bytes + a.local_bytes + a.non_local_bytes <= 8192 * mib);
    std::cout << "blocks=" << p.key.gpu_layers << " gpu_cache=" << p.key.cache_on_device
              << " host=" << a.host_bytes << " local=" << a.local_bytes << " shared=" << a.non_local_bytes
              << " available_ram_needed=" << a.host_bytes + a.non_local_bytes + 1024 * mib << '\n';
    c.h.ram.available_bytes = 3563 * mib;
    c.none();
    const auto reasons = c.run().rejected;
    CHECK(std::any_of(reasons.begin(), reasons.end(), [](const auto& rejection) {
        return rejection.reason.find("Smaller placements need more available RAM") != std::string::npos;
    }));
}

void advanced_placement() {
    Case c;
    c.devices.push_back(add_gpu(c.h));
    c.r.require_gpu = true;
    c.r.priority = Priority::speed;
    c.r.auto_cache = true;
    auto& cap = c.r.limits.gpu.cap_bytes;
    auto p = c.best();
    const auto base = p.allocation.local_bytes + p.allocation.non_local_bytes - p.costs.device_cache;
    cap = base + 34 * mib / 8 + 4 * (128 * 128 + 64 * 64) * 4;
    CHECK(!c.best().advanced);
    auto& features = c.devices[0].techniques;
    const auto build = c.registry.backends[1].revision;
    features.push_back({build, "Flash Attention", "Q8_0", "llama"});
    p = c.best();
    CHECK(p.advanced && p.key.cache == "Q8_0" && p.costs.device_cache == 34 * mib / 8);
    --cap;
    CHECK(!c.best().advanced);
    features.push_back({build, "Flash Attention", "Q4_0", "llama"});
    c.registry.backends[1].techniques.push_back({Cache::q4, Support::experimental});
    CHECK(!c.best().advanced); // severe Qwen Q4 key regression excludes automatic use
    c.r.fixed_cache = Cache::q4; // isolated probe can compare it
    p = c.best();
    CHECK(p.key.cache == "Q4_0" && p.costs.device_cache == 18 * mib / 8);
    c.r.fixed_cache.reset();
    c.r.priority = Priority::quality;
    CHECK(!c.best().advanced);
    c.r.priority = Priority::speed;
    c.r.auto_cache = false;
    CHECK(!c.best().advanced);

    c.models[0] = model(true);
    cap = 8192 * mib;
    p = c.best();
    CHECK(p.moe && p.key.cpu_expert_layers == 0 && p.key.gpu_layers == 4);
    const auto full = p.costs.device_weights;
    cap = p.allocation.local_bytes + p.allocation.non_local_bytes - p.costs.device_cache - 64 * 1024;
    p = c.best();
    CHECK(p.key.cpu_expert_layers == 1 && p.key.gpu_layers == 4);
    CHECK(p.costs.device_weights == full - 3 * 512 * 256 * 4 / 256 * 144);
    CHECK(p.costs.host_weights + p.costs.device_weights == c.models[0].info.weight_bytes);
    c.registry.backends[1].host_experts = false;
    CHECK(c.best().key.gpu_layers == 3);
    c.models[0].info.active_experts = 5;
    c.none();
    c.models[0].info.active_experts.reset();
    c.none();
}

void ordering_and_evidence() {
    Case c;
    Model larger = c.models[0];
    larger.revision = "higher precision";
    larger.id = "higher precision";
    larger.info.file_type = 18;
    larger.download_bytes = 250 * mib;
    for (auto& t : larger.info.tensors) {
        if (t.encoding != "Q4_K") continue;
        t.encoding = "Q6_K";
        larger.info.weight_bytes += t.elements / 256 * 66;
        t.bytes = t.elements / 256 * 210;
    }
    c.models.push_back(larger);
    c.r.priority = Priority::quality;
    CHECK(c.best().weight_bits == 6 && c.best().download_bytes == 250 * mib);
    c.r.priority = Priority::speed;
    CHECK(c.best().weight_bits == 4);
    std::reverse(c.models.begin(), c.models.end());
    CHECK(c.best().weight_bits == 4);
    c.r.min_weight_bits = 5;
    CHECK(c.best().weight_bits == 6);
    c.r.limits.ram.cap_bytes = c.best().allocation.host_bytes - 1;
    c.none(); // never weaken a hard quality floor
    c.r = request();
    c.models.erase(c.models.begin());
    auto cpu = c.best();
    Calibration sample{cpu.key, 3, 40, 80, cpu.allocation, "synthetic test"};
    c.registry.calibration = {sample};
    CHECK(c.best().measured.has_value());
    c.h.platform = Platform::mobile;
    CHECK(!c.best().measured);
    c.h.platform = Platform::unknown;
    c.h.ac_power = false;
    CHECK(!c.best().measured);
    c.h.ac_power.reset();
    ++c.r.context;
    CHECK(!c.best().measured);
    --c.r.context;
    c.registry.calibration[0].trials = 2;
    CHECK(!c.best().measured);
    c.registry.calibration[0] = sample;
    c.registry.calibration[0].key.build += "different";
    CHECK(!c.best().measured);
    c.registry.calibration[0] = sample;
    c.registry.calibration[0].peak.host_bytes = 9000 * mib;
    c.none();

    // Synthetic external pack only. Exercise cross-engine comparison and
    // exclusion on stale machine data, unreviewed license and missing costs.
    auto& registry = c.registry;
    registry.calibration = {sample};
    ExternalProfile ext;
    ext.key = cpu.key;
    ext.key.backend = "Strata";
    ext.key.build = "test fixture";
    ext.key.model_revision = "test pack";
    ext.model = "test pack";
    ext.architecture = "pack";
    ext.quantization = "test";
    ext.bits = 4;
    ext.parameters = cpu.parameters;
    ext.download = 100 * mib;
    ext.license_reviewed = true;
    ext.quality_reviewed = true;
    ext.status = Support::validated;
    ext.evidence = "synthetic placement";
    ext.footprint = cpu.costs;
    // Compare timing only at equal evidence strength. Label both
    // synthetic profiles validated for this fixture alone.
    registry.backends[0].status = Support::validated;
    registry.backends[0].techniques[0].status = Support::validated;
    registry.external.push_back(ext);
    auto& entry = registry.external[0];
    CHECK(c.best().target == Target::cpu);
    registry.calibration.push_back({ext.key, 5, 10, 55, cpu.allocation, "synthetic comparison"});
    CHECK(c.best().key.backend == "Strata");
    CHECK(explain(c.best(), c.r, false).find("External recommendation only") != std::string::npos);
    entry.status = Support::experimental;
    CHECK(c.run().plans.size() == 1 && c.best().target == Target::cpu);
    entry.status = Support::validated;
    entry.quality_reviewed = false;
    CHECK(c.best().target == Target::cpu);
    entry.quality_reviewed = true;
    registry.backends.back().research_only = true;
    CHECK(c.best().target == Target::cpu);
    registry.backends.back().research_only = false;
    CHECK(c.best().measured->trials == 5);
    // Hold threads constant. The lower first-token latency wins for an
    // interactive request, even though the entire job takes longer.
    c.r.limits.responsiveness = Responsiveness::responsive;
    registry.calibration[0].key.threads = 6;
    registry.calibration[1].key.threads = 6;
    entry.key.threads = 6;
    registry.calibration[1].median_completion_us = 120;
    CHECK(c.best().key.backend == "Strata");
    c.r.limits.responsiveness = Responsiveness::throughput;
    c.r.reserve_cores = 2;
    CHECK(c.best().target == Target::cpu);
    c.r = request();
    registry.calibration[0] = sample;
    registry.calibration[1].key = ext.key;
    registry.calibration[1].median_completion_us = 55;
    entry = ext;
    entry.key.machine_revision += "different driver";
    CHECK(c.best().target == Target::cpu);
    entry = ext;
    entry.license_reviewed = false;
    CHECK(c.best().target == Target::cpu);
    entry = ext;
    entry.footprint.reset();
    CHECK(c.best().target == Target::cpu);
    entry = ext;
    entry.footprint->host_engine = std::numeric_limits<Bytes>::max();
    CHECK(c.best().target == Target::cpu);
    entry = ext;
    registry.backends[0].status = Support::experimental;
    registry.backends[0].techniques[0].status = Support::experimental;
    entry.status = Support::experimental;
    c.r.validated_only = true;
    c.none();
    entry.status = Support::validated;
    CHECK(c.best().status == Support::validated);
    registry.backends.back().status = Support::unsupported;
    c.none();
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--qwen") {
            qwen_placement(argv[2]);
            return 0;
        }
        if (argc == 2) {
            std::ofstream output(argv[1], std::ios::binary);
            output << planning_fixture::file();
            output.close();
            return output ? 0 : 1;
        }
        cpu_and_user_policy();
        compatibility();
        placement();
        mixed_adapters();
        package_metadata();
        cuda_capability();
        advanced_placement();
        ordering_and_evidence();
        std::cout << "Planning checks passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
