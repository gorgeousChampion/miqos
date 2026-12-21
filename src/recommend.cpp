#include "placement.hpp"

#include <algorithm>
#include <tuple>

namespace miqos::planning {
namespace {
using detail::Missing;

bool usable(Support status) {
    return status == Support::experimental || status == Support::validated;
}

bool contains(const std::vector<std::string>& values, std::string_view item) {
    return std::find(values.begin(), values.end(), item) != values.end();
}

double share(Bytes used, Bytes limit) {
    return limit ? static_cast<double>(used) / static_cast<double>(limit) : 0;
}

// These are preference tie breakers, never throughput predictions. Only
// matched repeated observations may contribute latency to this ordering.
bool preferred(const Plan& a, const Plan& b, const Request& r) {
    const auto quality = [](const Plan& p) {
        return std::tuple{!p.advanced, p.weight_bits, p.parameters};
    };
    const auto evidence = [](const Plan& p) {
        return std::pair{p.status == Support::validated, p.measured.has_value()};
    };
    if (r.priority == Priority::quality && quality(a) != quality(b)) return quality(a) > quality(b);
    if (evidence(a) != evidence(b)) return evidence(a) > evidence(b);
    if (a.measured && b.measured) {
        const bool interactive = r.limits.responsiveness == Responsiveness::responsive;
        const auto time = [&](const Calibration& c) {
            return interactive ? c.median_first_token_us : c.median_completion_us;
        };
        if (time(*a.measured) != time(*b.measured)) return time(*a.measured) < time(*b.measured);
    }
    if (r.limits.responsiveness == Responsiveness::responsive &&
        (a.pressure > 0.8) != (b.pressure > 0.8)) return a.pressure <= 0.8;
    if (r.priority != Priority::speed && a.advanced != b.advanced) return !a.advanced;
    if (a.key.context != b.key.context) return a.key.context > b.key.context;
    if (r.priority == Priority::balanced && quality(a) != quality(b)) return quality(a) > quality(b);
    const auto offload = [](const Plan& p) {
        if (p.routing) {
            const auto& r = *p.routing;
            const auto active = static_cast<double>(r.device_active);
            return active / (active + static_cast<double>(r.host_active));
        }
        const auto device = static_cast<double>(p.costs.device_weights);
        return device / (device + static_cast<double>(p.costs.host_weights));
    };
    if (offload(a) != offload(b)) return offload(a) > offload(b);
    if (a.key.cache_on_device != b.key.cache_on_device) return a.key.cache_on_device;
    if (a.advanced != b.advanced) return !a.advanced;
    if (a.advanced && a.cache_bytes_per_element != b.cache_bytes_per_element)
        return a.cache_bytes_per_element > b.cache_bytes_per_element;
    if (a.pressure != b.pressure) return a.pressure < b.pressure;
    if (a.download_bytes != b.download_bytes) return a.download_bytes < b.download_bytes;
    if (a.key != b.key) return a.key < b.key;
    return a.model < b.model;
}

struct Search {
    const HardwareProfile& hardware;
    const Request& request;
    const Registry& registry;
    std::span<const Acceleration> acceleration;
    Resources resources;
    Count threads;
    Report report;
    const std::function<void(const Plan&)>& visit;

    void reject(std::string subject, std::string reason, Support status = Support::unknown) {
        report.rejected.push_back({std::move(subject), std::move(reason), status});
    }

    const Calibration* observation(const Key& key) const {
        if (key.machine_revision.empty() || key.workload_revision.empty() ||
            key.model_revision.empty() || key.build.empty()) return nullptr;
        for (const auto& sample : registry.calibration) {
            if (sample.key == key && sample.trials >= 3 && sample.median_first_token_us &&
                sample.median_completion_us >= sample.median_first_token_us &&
                sample.peak.luid == key.luid && sample.peak.host_bytes &&
                (!key.luid || sample.peak.local_bytes) && !sample.source.empty()) return &sample;
        }
        return nullptr;
    }

    // One hard feasibility gate for all providers. A measured high-water
    // mark can raise a requirement, never lower a modeled component.
    struct Pressure { bool host{}, gpu{}; };
    bool feasible(Plan& p, const GpuInfo* gpu, std::string& reason, Pressure* pressure = nullptr) {
        ++report.evaluated;
        if ((request.exact_gpu_blocks && *request.exact_gpu_blocks != p.key.gpu_layers) ||
            (request.exact_cpu_expert_blocks && (!p.moe || *request.exact_cpu_expert_blocks != p.key.cpu_expert_layers))) {
            reason = "Requested static placement unavailable or outside resource limits.";
            return false;
        }
        if (p.key.gpu_layers > request.max_gpu_blocks) {
            reason = "Placement exceeds the GPU block limit.";
            return false;
        }
        OperatingPoint power{hardware.platform, Platform::unknown, hardware.ac_power,
                             hardware.cpu.max_mhz, hardware.cpu.limit_mhz, {}, {}};
        if (gpu) {
            power.gpu = gpu->deployment;
            power.gpu_limit_mw = gpu->telemetry.enforced_mw;
            power.gpu_max_bandwidth_bps = gpu->telemetry.max_bandwidth_bps;
        }
        if (p.target == Target::external && p.key.power != power) {
            reason = "The platform or power conditions differ from the supplied evidence.";
            return false;
        }
        p.key.power = power;
        const auto allocation = p.costs.allocation(p.key.luid);
        if (!allocation) {
            reason = "Memory estimate overflow.";
            return false;
        }
        p.allocation = *allocation;
        auto& use = p.allocation;
        if (const auto* sample = observation(p.key)) {
            p.measured = *sample;
            use.host_bytes = std::max(use.host_bytes, sample->peak.host_bytes);
            use.local_bytes = std::max(use.local_bytes, sample->peak.local_bytes);
            use.non_local_bytes = std::max(use.non_local_bytes, sample->peak.non_local_bytes);
        }
        if (request.validated_only && p.status != Support::validated) {
            reason = "Your request requires a validated configuration.";
            return false;
        }
        if (request.commit_limit) {
            auto remaining = *request.commit_limit;
            for (auto bytes : {use.host_bytes, use.local_bytes, use.non_local_bytes}) {
                if (bytes > remaining) {
                    reason = "Insufficient private commit allowance including graphics backing.";
                    return false;
                }
                remaining -= bytes;
            }
        }
        if (!resources.fits(use)) {
            reason = "The model, cache and runtime exceed the RAM allowance. Try a smaller model or free RAM.";
            if (gpu) {
                const auto it = std::find_if(resources.options.begin(), resources.options.end(),
                    [&](const auto& o) { return o.adapter_luid == gpu->adapter_luid; });
                if (it == resources.options.end() || !it->memory.headroom_bytes)
                    reason = "A reliable GPU budget is unavailable.";
                else if (use.non_local_bytes > it->non_local_limit_bytes)
                    reason = "The shared staging allowance is missing or too small.";
                else if (use.local_bytes > it->memory.allowed_bytes ||
                         use.non_local_bytes > it->memory.allowed_bytes - use.local_bytes) {
                    if (pressure) pressure->gpu = true;
                    reason = "The GPU allowance after reserves is too small. Try CPU placement or a smaller model.";
                } else {
                    if (pressure) pressure->host = true;
                    if (gpu->kind == GpuKind::integrated)
                        reason = "Graphics and CPU allocations together exceed the shared RAM allowance.";
                }
            }
            return false;
        }
        p.pressure = share(use.host_bytes, resources.ram.allowed_bytes);
        if (gpu) {
            p.device = gpu->model;
            p.integrated = gpu->kind == GpuKind::integrated;
            const auto it = std::find_if(resources.options.begin(), resources.options.end(),
                [&](const auto& o) { return o.adapter_luid == gpu->adapter_luid; });
            const auto shared = p.integrated ? use.local_bytes : use.non_local_bytes;
            p.pressure = std::max({share(use.host_bytes + shared, it->host_limit_bytes),
                                   share(use.local_bytes + use.non_local_bytes, it->memory.allowed_bytes),
                                   share(use.non_local_bytes, it->non_local_limit_bytes)});
        }
        ++report.feasible;
        return true;
    }

    void evaluate(const Model& model, const detail::Layout& l, const Backend& engine,
                  const GpuInfo* gpu) {
        const auto& info = model.info;
        const auto subject = model.id + " / " + engine.id + (gpu ? " / " + gpu->model : "");
        const Acceleration* proof = nullptr;
        if (gpu) {
            if (engine.vendor && *engine.vendor != gpu->vendor_id)
                return reject(subject, "Backend does not support this GPU vendor.", Support::unsupported);
            for (const auto& a : acceleration) {
                if (a.luid == gpu->adapter_luid && a.vendor == gpu->vendor_id && a.target == engine.target &&
                    usable(a.status) && !a.evidence.empty()) {
                    if (proof) return reject(subject, "Ambiguous accelerator evidence.");
                    proof = &a;
                }
            }
            if (!proof) return reject(subject, "No matching compute capability probe. Adapter discovery alone is insufficient.");
        }
        if (engine.status == Support::unsupported)
            return reject(subject, "This backend is disabled.", Support::unsupported);
        if (!usable(engine.status) || engine.id.empty() || engine.revision.empty() || engine.dependency.empty() ||
            !engine.host_overhead || !*engine.host_overhead || !engine.device_overhead ||
            !engine.shared_staging || (gpu && !*engine.device_overhead)) {
            return reject(subject, "Missing compatibility, version or runtime cost evidence.");
        }
        if (!contains(engine.architectures, info.architecture) || !contains(engine.tokenizers, info.tokenizer) ||
            std::any_of(info.tensors.begin(), info.tensors.end(),
                [&](const auto& t) { return !contains(engine.encodings, t.encoding); })) {
            return reject(subject, "This build profile does not cover the architecture, tokenizer or all tensor types.",
                          Support::unsupported);
        }

        std::optional<Plan> best;
        Pressure pressure;
        bool unavailable = false;
        std::string reason = "No enabled cache technique for this build.";
        std::vector<Count> contexts{request.context};
        const auto goal = static_cast<Count>(std::min<Bytes>(request.preferred_context, *info.attention.context));
        for (auto n = goal; n > request.context; n /= 2) contexts.push_back(n);
        for (const auto& technique : engine.techniques) {
            const auto* format = profile(technique.pair);
            if (!format || !usable(technique.status) || !request.permits(technique.pair)) continue;
            const bool advanced = technique.pair != Cache::f16;
            if (advanced && engine.target == Target::cuda && !request.auto_cache && !request.fixed_cache)
                continue; // legacy --advanced never authorized CUDA compression
            const std::string method(format->method), label(format->label);
            if (!technique.architecture.empty() && technique.architecture != info.architecture) continue;
            // Restrict CUDA evidence to the b13361 Qwen2 geometry in 017.
            if (advanced && engine.target == Target::cuda &&
                (engine.revision != "b13361" || !gpu || gpu->device_id != 0x28e0 ||
                 l.layers != 28 || l.heads != 28 || l.kv_heads != 4 || l.key_width != 128 ||
                 l.value_width != 128 || l.moe || request.sequences != 1 || request.context > 4096)) {
                unavailable = true;
                continue;
            }
            if (advanced && proof && (format->flash || engine.target == Target::cuda) &&
                std::find(proof->techniques.begin(), proof->techniques.end(),
                    Feature{engine.revision, method, label, info.architecture}) == proof->techniques.end()) {
                unavailable = true;
                continue;
            }
            Plan base;
            base.model = model.id;
            base.architecture = info.architecture;
            base.quantization = gguf::file_type_name(*info.file_type);
            base.dependency = engine.dependency;
            base.dependency_download = engine.dependency_download;
            base.download_bytes = model.download_bytes;
            base.file_bytes = info.file_bytes;
            base.target = engine.target;
            base.status = !l.moe && info.shard_data_offsets.empty() && engine.status == Support::validated && technique.status == Support::validated &&
                (!proof || proof->status == Support::validated) ? Support::validated : Support::experimental;
            base.parameters = info.stored_elements;
            base.weight_bits = l.bits;
            base.moe = l.moe;
            base.advanced = advanced;
            base.cache_bytes_per_element = (share(format->key.bytes, format->key.elements) +
                                             share(format->value.bytes, format->value.elements)) / 2;
            base.evidence = l.suitability + (proof ? " " + proof->evidence + "." : "");
            if (!info.shard_data_offsets.empty()) base.evidence += " Complete shard set. Planning only.";
            base.key = {model.revision, engine.id, engine.revision, request.machine_revision,
                        request.workload_revision, method, label, request.task,
                        request.context, request.sequences, threads, l.layers, 0, 0, std::nullopt, false};
            if (gpu) base.key.luid = gpu->adapter_luid;
            // b13361 takes the suffix of [blocks..., output]. Require at
            // least one transformer block for a GPU recommendation.
            const auto last = gpu ? l.layers : 0u;
            const auto first = gpu && engine.partial ? 1u : last;
            for (Count stage = first; stage <= last; ++stage) {
                if (advanced && engine.target == Target::cuda && stage != l.layers) continue;
                const auto offload = stage;
                const auto host_blocks = l.layers - offload;
                const auto variants = l.moe && engine.host_experts ? offload : 0u;
                // Search conventional splits at every depth. Sample extra CPU
                // expert prefixes at up to eight interior points, keeping both
                // endpoints and every boundary for full attention offload.
                const auto stride = request.experimental_moe && stage != last ? 1 + variants / 9 : 1u;
                for (Count i = 0; i <= (variants + stride - 1) / stride; ++i) {
                    const auto extra = std::min(i * stride, variants);
                    for (Count ctx : contexts) {
                        if (advanced && engine.target == Target::cuda && ctx > 4096) continue;
                        for (int cache = 0; cache <= (gpu ? 1 : 0); ++cache) {
                            if (gpu && advanced && !cache) continue;
                            Plan candidate = base;
                            auto& key = candidate.key;
                            key.context = ctx;
                            key.gpu_layers = offload;
                            key.output_on_device = gpu != nullptr;
                            key.cpu_expert_layers = l.moe ? host_blocks + extra : 0;
                            key.cache_on_device = cache != 0;
                            try {
                                candidate.costs = detail::estimate(info, l, engine, technique, key, gpu);
                                if (l.moe) candidate.routing = detail::routing_cost(info, l, candidate);
                            } catch (const Missing& e) {
                                reason = e.reason;
                                continue;
                            } catch (const detail::Overflow&) {
                                reason = "Memory estimate overflow.";
                                continue;
                            }
                            if (feasible(candidate, gpu, reason, &pressure)) {
                                if (visit) visit(candidate);
                                if (!best || preferred(candidate, *best, request)) best = std::move(candidate);
                            }
                        }
                    }
                }
            }
        }
        if (unavailable) reject(subject + " advanced cache", "No matching build and adapter feature evidence.");
        if (best) report.plans.push_back(std::move(*best));
        else if (pressure.host && pressure.gpu)
            reject(subject, "Larger placements exceed GPU headroom. Smaller placements need more available RAM.");
        else reject(subject, reason);
    }

    void external(const Backend& engine) {
        if (request.fixed_cache || engine.research_only || engine.status == Support::unsupported)
            return reject(engine.id, "This backend is disabled.", Support::unsupported);
        bool found = false;
        for (const auto& e : registry.external) {
            const auto& k = e.key;
            if (k.backend != engine.id || k.task != request.task ||
                k.machine_revision.empty() || k.machine_revision != request.machine_revision ||
                k.workload_revision.empty() || k.workload_revision != request.workload_revision ||
                k.context < request.context || k.context > std::max(request.context, request.preferred_context) ||
                k.sequences != request.sequences || !k.threads || k.threads > threads ||
                (request.require_gpu && !k.luid) || (e.advanced && !request.advanced)) continue;
            found = true;
            const auto subject = engine.id + " / " + e.model;
            if (!e.quality_reviewed || !observation(k) || e.status != Support::validated || e.evidence.empty() || k.build.empty() || k.model_revision.empty() ||
                e.model.empty() || e.architecture.empty() || e.quantization.empty() ||
                !e.bits || e.bits < request.min_weight_bits || !e.parameters || !e.license_reviewed ||
                !e.download || !e.footprint || k.cache.empty() || k.technique.empty() ||
                !k.layers || k.gpu_layers > k.layers || k.cpu_expert_layers > k.layers ||
                (!e.moe && k.cpu_expert_layers) || (k.luid && !k.gpu_layers) ||
                (!k.luid && (k.gpu_layers || k.cache_on_device || k.output_on_device)) || engine.dependency.empty() ||
                (!engine.revision.empty() && engine.revision != k.build)) {
                reject(subject, "External pack needs validation, matched measurements, quality, license and complete cost evidence.");
                continue;
            }
            const auto& cost = *e.footprint;
            const GpuInfo* gpu = nullptr;
            if (k.luid) {
                for (const auto& item : hardware.gpu.adapters)
                    if (item.adapter_luid == *k.luid) gpu = &item;
            }
            if ((k.luid && (!gpu || !hardware.gpu.discovery_complete || !cost.device_engine ||
                            !cost.device_buffers || !cost.device_weights)) ||
                !cost.host_engine || !cost.host_buffers || (!cost.host_weights && !cost.device_weights) ||
                (k.cache_on_device ? !cost.device_cache : !cost.host_cache)) {
                reject(subject, "External placement is missing a required memory component or device.");
                continue;
            }
            Plan p;
            p.key = k;
            p.model = e.model;
            p.architecture = e.architecture;
            p.quantization = e.quantization;
            p.target = Target::external;
            p.status = e.status;
            p.evidence = e.evidence;
            p.weight_bits = e.bits;
            p.parameters = e.parameters;
            p.download_bytes = *e.download;
            p.dependency = engine.dependency;
            p.dependency_download = engine.dependency_download;
            p.costs = cost;
            p.advanced = e.advanced;
            p.moe = e.moe;
            std::string reason;
            if (feasible(p, gpu, reason)) {
                if (visit) visit(p);
                report.plans.push_back(std::move(p));
            } else reject(subject, reason);
        }
        if (!found) reject(engine.id, "No matching external model pack, device and workload evidence.");
    }
};
} // namespace

Report recommend(const HardwareProfile& hardware, std::span<const Model> models,
                 const Request& request, const Registry& registry,
                 std::span<const Acceleration> acceleration, const std::function<void(const Plan&)>& visit) {
    const auto& cpu = hardware.cpu;
    Search s{hardware, request, registry, acceleration,
             budget_resources(hardware, request.limits), 0, {}, visit};
    if (!request.context || request.context > 1048576 || !request.sequences || request.sequences > 64 ||
        request.preferred_context > 1048576 ||
        (request.preferred_context && request.preferred_context < request.context)) {
        s.reject("Request", "Check context and sequence limits. Preferred context cannot be below required context.");
        return std::move(s.report);
    }
    if (cpu.architecture != CpuArchitecture::x86_64 || !cpu.physical_cores ||
        cpu.logical_processors < cpu.physical_cores || request.reserve_cores >= cpu.physical_cores) {
        s.reject("CPU", "A supported x64 CPU and at least one unreserved physical core are required.");
        return std::move(s.report);
    }
    Count keep = 0;
    if (cpu.physical_cores > 1) {
        if (request.limits.responsiveness == Responsiveness::responsive)
            keep = 1 + (cpu.physical_cores - 1) / 4;
        else if (request.limits.responsiveness == Responsiveness::balanced) keep = 1;
    }
    s.threads = cpu.physical_cores - std::max(keep, request.reserve_cores);
    if (!s.resources.ram.allowed_bytes) {
        s.reject("RAM", "No RAM allowance remains. Set a RAM cap or free memory without using your reserve.");
        return std::move(s.report);
    }
    for (const auto& model : models) {
        try {
            const auto layout = detail::analyze(model, request);
            for (const auto& engine : registry.backends) {
                if (engine.target == Target::external) continue;
                if (engine.research_only) {
                    s.reject(engine.id, "Research only. No execution or recommendation.");
                    continue;
                }
                if (engine.requires_avx2_fma && (!cpu.features.avx2 || !cpu.features.fma)) {
                    s.reject(engine.id, "This Windows build profile requires AVX2 and FMA.", Support::unsupported);
                    continue;
                }
                if (engine.target == Target::cpu) {
                    if (!request.require_gpu) s.evaluate(model, layout, engine, nullptr);
                } else if (request.limits.gpu.cap_bytes && hardware.gpu.discovery_complete &&
                           !hardware.gpu.adapters.empty()) {
                    for (const auto& gpu : hardware.gpu.adapters) s.evaluate(model, layout, engine, &gpu);
                } else {
                    s.reject(engine.id, "GPU placement needs an explicit GPU cap and complete adapter discovery.");
                }
            }
        } catch (const Missing& e) {
            s.reject(model.id, e.reason, e.status);
        } catch (const detail::Overflow&) {
            s.reject(model.id, "Model geometry overflows byte accounting.");
        }
    }
    for (const auto& engine : registry.backends) if (engine.target == Target::external) s.external(engine);
    auto& plans = s.report.plans;
    std::sort(plans.begin(), plans.end(), [&](const auto& a, const auto& b) {
        return preferred(a, b, request);
    });
    if (plans.empty() && s.report.rejected.empty()) s.reject("Registry", "No eligible model or backend was provided.");
    return std::move(s.report);
}

} // namespace miqos::planning
