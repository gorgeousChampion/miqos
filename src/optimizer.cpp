#include "optimizer.hpp"
#include "packages.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace miqos::optimization {
namespace {
double resource(const Plan& p) {
    const auto& m = p.allocation;
    return double(m.host_bytes) + double(m.local_bytes) + double(m.non_local_bytes);
}

double combine(Goal goal, const Plan& p, double interval, double first, double total, double prompt) {
    switch (goal) {
    case Goal::generation: return interval;
    case Goal::prefill: return prompt;
    case Goal::first: return first;
    case Goal::context: // Context is maximized first, then latency.
    case Goal::latency: return total;
    case Goal::efficiency: return total * (resource(p) / mib);
    case Goal::responsive: return total * (1 + p.pressure) * (1 + p.key.threads / 16.);
    default: return .7 * total + .3 * first;
    }
}

double predicted_cost(const Plan& p, const Forecast& f, Goal goal) {
    return combine(goal, p, f.interval, f.first, f.total, f.prompt / f.inputs);
}

// Conventional, partially split and all routed experts on host.
unsigned family_id(const Key& k) {
    if (k.cpu_expert_layers <= k.layers - k.gpu_layers) return 0;
    return k.cpu_expert_layers == k.layers ? 2u : 1u;
}

bool order(const Candidate& a, const Candidate& b) {
    if (a.prediction != b.prediction) return a.prediction < b.prediction;
    if (a.plan.key != b.plan.key) return a.plan.key < b.plan.key;
    return a.settings < b.settings;
}

Bytes first_cores(Bytes mask, Count n) {
    Bytes result{};
    while (mask && n--) {
        result |= mask & (~mask + 1);
        mask &= mask - 1;
    }
    return result;
}
} // namespace

std::optional<MemoryRequest> loading_need(const Plan& p, Loading mode) {
    auto need = p.allocation;
    if (mode == Loading::copy) return need;
    if (p.key.build != "b13361" || p.advanced || p.integrated ||
        (p.target != Target::cuda && p.target != Target::cpu)) return {};
    if (mode == Loading::pageable) {
        if (p.target != Target::cuda || !p.key.luid) return {};
        return need; // don't spend speculative pinned-memory savings
    }
    if (mode != Loading::mapped || !p.file_bytes || !*p.file_bytes ||
        !p.costs.host_weights || *p.file_bytes < p.costs.host_weights) return {};
    const auto base = p.costs.allocation(p.key.luid);
    if (!base) return {};
    constexpr Bytes mask = 65535; // round up to Windows allocation granularity
    const auto other = base->host_bytes - p.costs.host_weights;
    const auto maximum = std::numeric_limits<Bytes>::max();
    if (*p.file_bytes > maximum - mask) return {};
    const auto view = (*p.file_bytes + mask) & ~mask;
    if (view > maximum - other) return {};
    // Windows retains the entire view, even for fully offloaded blocks.
    // Observed high water can raise this estimate but never lower it.
    need.host_bytes = std::max(need.host_bytes, other + view);
    return need;
}

bool lock_allowed(Bytes view, Bytes requested, Bytes minimum, Bytes maximum) {
    // Whole read-only view only. Leave half the existing minimum for
    // other pages and never adjust the process working set.
    return view && requested && view <= requested && requested <= 32 * mib &&
           minimum <= maximum && maximum != std::numeric_limits<Bytes>::max() &&
           view <= minimum / 2;
}

Forecast predict(const HardwareProfile& h, const Plan& p, Work w) {
    const auto& k = p.key;
    const auto& cpu = h.cpu;
    const auto& m = p.costs;
    const bool hybrid = cpu.core_classes.size() > 1;
    const double physical = std::max(1u, cpu.physical_cores);
    const double fast = hybrid ? cpu.core_classes.rbegin()->second : physical;
    const double threads = std::max(1u, k.threads);
    // SMT siblings share execution resources. E cores help compute more
    // than streaming traffic and can add a barrier at each layer.
    const double cores = std::min(threads, physical);
    const double extra = std::max(0., cores - fast);
    const double compute = cores - .5 * extra + .1 * (threads - cores);
    const double siblings = std::max(1., cpu.logical_processors / physical);
    const double lanes = std::max(1., std::min(fast, 2 * std::sqrt(physical)));
    const double clock = cpu.limit_mhz && cpu.max_mhz && *cpu.max_mhz
        ? std::clamp(double(*cpu.limit_mhz) / *cpu.max_mhz, .25, 1.) : 1.;
    const double host = 6e6 * std::min(lanes, compute) * clock; // bytes/ms
    const double barrier = .002 * threads * std::sqrt(siblings) + .004 * extra;
    const double fraction = double(k.gpu_layers) / std::max(1u, k.layers);
    const bool gpu = k.luid.has_value();
    const bool cuda = p.target == Target::cuda;
    const double limit = k.power.gpu_limit_mw
        ? std::clamp(std::sqrt(*k.power.gpu_limit_mw / 100000.), .5, 1.5) : 1.;
    const double peak = k.power.gpu_max_bandwidth_bps.value_or(0) / 1000.;
    const double device = p.integrated ? host : (peak > 0 ? .6 * peak : 128e6) * limit
        * (h.platform == Platform::mobile && h.ac_power == false ? .75 : 1.);
    const double weights = double(m.host_weights) + double(m.device_weights);
    const double fraction_on_host = 1 - fraction;
    const double layers = std::max(1u, k.layers);
    const double split = gpu && (fraction < 1 || !k.cache_on_device) ? .5 : 0;
    const double dispatch = cuda ? .1 + .01 * layers : .25 + .004 * layers;
    const double submission = gpu ? (1. / std::sqrt(compute) + dispatch) : 0;
    const double overhead = barrier + split + submission;
    Forecast f;
    // Tokenization remains the worker's responsibility. This estimate
    // cannot authorize a smaller context or a larger allocation.
    f.inputs = std::clamp(1u + w.prompt_bytes / 3, 1u, std::max(1u, k.context));
    const double used = std::min(1., (f.inputs + w.tokens / 2.) / std::max(1u, k.context));
    const double kv = used * (double(m.host_cache) / host + double(m.device_cache) / device);
    const double stream = weights * (fraction_on_host / host + fraction / device);
    f.interval = stream + kv + overhead;
    // Batched work amortizes reads, with a compute floor. Model pipeline
    // creation on the first Vulkan shape separately from decode.
    const double batches = std::ceil(f.inputs / 128.);
    const double parallel = std::max(1., std::sqrt(compute * lanes));
    const double compute_ms = weights * f.inputs * (fraction_on_host / (host * parallel)
                             + fraction / (device * (cuda ? 32. : 24.)));
    const double pipeline = p.target == Target::vulkan ? layers * fraction * (w.resident ? 0 : 16.) : 0;
    f.prompt = std::max(stream * batches, compute_ms) + batches * (kv + overhead) + pipeline;
    if (p.routing) {
        const auto& r = *p.routing;
        // Ranking scenarios only. Model one read per selected slice and
        // two operations per active element. Effective compute is unknown.
        const double cpu_ops = 32e6 * compute * clock;
        const double gpu_ops = (cuda ? 6000e6 : 3000e6) * limit;
        const auto work_ms = [&](double host_bytes, double device_bytes, double n) {
            // GEMVs include router and shared weights. Add a softmax
            // allowance and the QK/AV work over visible positions.
            const auto visible = n == 1 ? used * k.context : (n + 1) / 2;
            const auto attention = layers * double(r.attention_ops_per_position) * visible;
            const auto router = layers * 5. * double(r.experts);
            const auto device_attention = k.cache_on_device ? fraction : 0.;
            const auto host_ops = 2 * double(r.host_elements) + router * fraction_on_host
                                + attention * (1 - device_attention);
            const auto device_ops = 2 * double(r.device_elements) + router * fraction
                                  + attention * device_attention;
            return std::max(host_bytes / host, n * host_ops / cpu_ops)
                 + std::max(device_bytes / device, n * device_ops / gpu_ops);
        };
        const double transfer = p.integrated ? 0 : double(r.transfer_bytes) / 8e6;
        const double sync = .02 * r.crossings;
        f.interval = work_ms(double(r.host_active), double(r.device_active), 1)
                   + kv + overhead + transfer + sync;
        // Uniform independent token routes. Correlated prompts can
        // reuse more slices, skew and paging are not measured here.
        const auto prefill = [&](Count n) {
            const double experts = double(r.experts), selected = double(r.selected);
            const auto extra_slices = std::max(0., experts * (1 - std::pow(1 - selected / experts, n)) - selected);
            const auto read = [&](Bytes active, Bytes routed) {
                return double(active) + double(routed / r.experts) * double(extra_slices);
            };
            return work_ms(read(r.host_active, r.host_routed),
                           read(r.device_active, r.device_routed), n)
                 + kv + overhead + n * transfer + sync;
        };
        f.prompt = pipeline + (f.inputs / 128) * prefill(128);
        if (f.inputs % 128) f.prompt += prefill(f.inputs % 128);
    }
    // Hashing reads the required installed DLLs. Compressed archive
    // size has no bearing on the work done by an isolated launch.
    const auto* pkg = package(p.target);
    f.init = 60 + (gpu ? 200 : 0) + (pkg ? double(pkg->installed()) / 1e6 : 0.);
    f.load = 10 + weights / 2e6 + double(m.device_weights) / (cuda ? 10e6 : 6e6);
    f.setup = 5 + (double(m.host_cache) + double(m.device_cache)) / 8e6;
    const double cold = f.init + f.load + f.setup;
    const double answer = f.prompt + .1 + overhead;
    f.first = (w.resident ? 0 : cold) + answer;
    f.total = f.first + f.interval * (std::max(1u, w.tokens) - 1);
    f.trial = cold + answer + f.interval * (std::max(1u, w.tokens) - 1) + 30;
    // Registry evidence carries whole cold timings only. Never infer
    // prompt throughput by subtracting a model startup estimate.
    if (!w.resident && p.measured) {
        f.first = p.measured->median_first_token_us / 1000.;
        f.total = p.measured->median_completion_us / 1000.;
        f.trial = f.total + 30;
    }
    return f;
}

Space generate(const HardwareProfile& h, const Model& model, const Request& r, const Registry& registry,
               std::span<const Acceleration> proof, Goal goal, Work work) {
    Space space{};
    space.goal = goal;
    space.tokens = work.tokens;
    space.work = work;
    if (!work.requests || !work.prompt_bytes || !work.tokens || work.tokens > 2048 || work.tokens >= r.context ||
        !r.context || r.context > 1048576 || (r.preferred_context && r.preferred_context < r.context) ||
        r.preferred_context > 1048576 || r.sequences != 1 || r.reserve_cores >= h.cpu.physical_cores) {
        space.rejected.push_back({"Request", "Check required context, response, conversation and core reservations."});
        return space;
    }
    if (model.info.inventory || model.info.experts.value_or(0) || r.experimental_moe) {
        if (!r.experimental_moe || !model.info.inventory || !model.info.experts.value_or(0) ||
            r.priority == Priority::quality || r.validated_only || !r.permits(Cache::f16) ||
            r.auto_cache || r.advanced || r.exact_gpu_blocks || r.exact_cpu_expert_blocks) {
            space.rejected.push_back({"MoE", "No quality-validated automatic placement. Experimental search requires consent and F16."});
            return space;
        }
    }
    const auto cores = h.cpu.physical_cores;
    const auto fast = h.cpu.core_classes.size() > 1 ? h.cpu.core_classes.rbegin()->second : cores;
    // Reserve-only reductions, never increase the user's CPU allowance.
    std::vector<Count> reservations{r.reserve_cores};
    const auto bandwidth = static_cast<Count>(std::ceil(2 * std::sqrt(double(cores))));
    for (Count n : {fast, std::min(fast, bandwidth), std::max(1u, fast / 2), 1u})
        if (n < cores && cores - n > reservations.back()) reservations.push_back(cores - n);

    using Group = std::tuple<std::string, std::optional<Bytes>, Count, std::string, bool, unsigned, Count, unsigned>;
    std::map<Group, Candidate> frontier;
    auto scan = [&](Count context, bool probe_only) {
        bool any = false;
        for (auto reserve : reservations) {
            auto query = r;
            query.reserve_cores = reserve;
            query.context = context;
            query.preferred_context = 0;
            auto report = recommend(h, {&model, 1}, query, registry, proof, [&](const Plan& p) {
                const auto& k = p.key;
                if (p.target == Target::external) return; // recommendation only
                if (r.experimental_moe && (!p.moe || !p.routing || p.advanced || k.build != "b13361" ||
                    (p.target != Target::cpu && p.target != Target::cuda))) { ++space.excluded; return; }
                if (r.priority == Priority::quality && p.advanced) { ++space.excluded; return; }
                any = true;
                if (probe_only) return;
                // Retain a representative per family, including a lower split
                // for refinement. Never materialize the placement product.
                Group group{k.backend, k.luid, k.threads, k.cache, k.cache_on_device,
                            k.gpu_layers == k.layers ? 2u : k.gpu_layers * 4ULL < k.layers * 3ULL ? 0u : 1u, k.context, p.moe ? family_id(k) : 0u};
                const auto forecast = predict(h, p, work);
                Candidate c{p, baseline(p), predicted_cost(p, forecast, goal), {}, false, forecast};
                // Prefer the less aggressive pair for small estimated differences.
                // These are caution margins, not measured accuracy losses.
                if (p.advanced) c.prediction *= 1.05 + .02 * (2 - p.cache_bytes_per_element);
                auto it = frontier.find(group);
                if (it == frontier.end() || order(c, it->second)) frontier.insert_or_assign(group, std::move(c));
            });
            space.generated += report.evaluated;
            space.excluded += report.evaluated - report.feasible;
            if (!probe_only && reserve == r.reserve_cores) space.rejected = std::move(report.rejected);
        }
        return any;
    };
    auto ctx = r.context;
    if (goal == Goal::context || r.preferred_context) {
        Count high = static_cast<Count>(std::min<Bytes>(model.info.attention.context.value_or(ctx),
                                                      r.preferred_context ? r.preferred_context : 1048576));
        // The dense footprint is monotone with context at fixed placement.
        while (ctx < high) {
            const auto mid = ctx + (high - ctx + 1) / 2;
            if (scan(mid, true)) ctx = mid;
            else high = mid - 1;
        }
    }
    scan(ctx, false);
    for (auto& [group, c] : frontier) space.candidates.push_back(std::move(c));
    auto& list = space.candidates;
    std::sort(list.begin(), list.end(), order);
    if (list.empty()) return space;
    // A single perturbation at a time around the leading member of each
    // family. Nonstandard variants must win verified trials before launch.
    const size_t base = list.size();
    for (size_t i = 0; i < base; ++i) {
        const auto seed = list[i];
        const auto& k = seed.plan.key;
        if (std::any_of(list.begin(), list.begin() + i, [&](const Candidate& c) {
            return c.plan.key.backend == k.backend && c.plan.key.luid == k.luid;
        })) continue;
        auto add = [&](Settings settings) {
            ++space.generated;
            list.push_back({seed.plan, settings, seed.prediction * 1.01, {}, false, seed.forecast});
        };
        if (seed.plan.target == Target::external) continue;
        for (const auto& b : registry.backends) if (b.id == k.backend) {
            if (b.tune_loading && !work.resident && !model.info.split && model.info.data_offset % 32 == 0) {
                // Hold placement, precision, thread count and batch constant.
                // No projected speedup. Admit only fully affordable challengers.
                const auto resources = budget_resources(h, r.limits);
                for (auto mode : {Loading::mapped, Loading::pageable}) {
                    const auto need = loading_need(seed.plan, mode);
                    if (!need || !resources.fits(*need)) continue;
                    auto alternate = seed.settings;
                    alternate.loading = mode;
                    add(alternate);
                }
            }
            if (!seed.plan.moe && b.tune_flash && k.luid && k.cache_on_device && k.gpu_layers == k.layers && !seed.plan.advanced)
                add({128, 128, true});
            if (b.tune_batch && work.prompt_bytes > 64 && ctx >= 128) {
                add({128, 64, seed.settings.flash});
                add({64, 64, seed.settings.flash});
            }
        }
        if (!k.luid && h.cpu.core_masks.size() > 1)
            for (const auto& [level, mask] : h.cpu.core_masks) {
                const auto n = std::min<Count>(static_cast<Count>(std::popcount(mask)), k.threads);
                auto p = std::find_if(list.begin(), list.begin() + base, [&](const auto& c) {
                    return c.plan.key.backend == k.backend && !c.plan.key.luid && c.plan.key.threads <= n &&
                           c.plan.key.cache == k.cache;
                });
                if (p != list.begin() + base) {
                    auto pinned = *p;
                    pinned.settings.affinity = first_cores(mask, pinned.plan.key.threads);
                    pinned.prediction *= 1.02;
                    ++space.generated;
                    list.push_back(std::move(pinned));
                }
            }
    }
    diversify(space);
    return space;
}

// Only standard settings can seed delivery. Rebuild the prefix after
// the execution adapter's independent private commit check as well.
void diversify(Space& space) {
    auto& list = space.candidates;
    std::sort(list.begin(), list.end(), order);
    auto first = std::find_if(list.begin(), list.end(), [](const auto& c) { return c.settings == baseline(c.plan); });
    if (first == list.end()) { list.clear(); return; }
    std::rotate(list.begin(), first, first + 1);
    size_t next = 1;
    auto include = [&](auto family) {
        for (size_t i = next; i < list.size() && next < 8; ++i) {
            if (list[i].settings != baseline(list[i].plan)) continue;
            if (std::none_of(list.begin(), list.begin() + next, [&](const auto& other) {
                return family(list[i].plan.key) == family(other.plan.key);
            })) {
                std::rotate(list.begin() + next, list.begin() + i, list.begin() + i + 1);
                ++next;
            }
        }
    };
    // Give each eligible API a chance before perturbing the incumbent.
    // This preserves the Quick/Deep launch limits and cost gate.
    include([](const Key& k) { return k.backend; });
    // Keep the copy incumbent first. Compare its loading variants inside
    // the existing trial limits, without expanding the placement product.
    for (auto mode : {Loading::mapped, Loading::pageable}) {
        auto it = std::find_if(list.begin() + next, list.end(), [&](const Candidate& c) {
            return c.settings.loading == mode && c.plan.key == list.front().plan.key;
        });
        if (it != list.end()) {
            std::rotate(list.begin() + next, it, it + 1);
            ++next;
        }
    }
    if (list.front().plan.moe) include([](const Key& k) { return k.luid ? family_id(k) : 3u; });
    include([](const Key& k) { return std::tie(k.backend, k.luid); });
    include([](const Key& k) { return k.cache; });
    include([](const Key& k) {
        return std::tuple{k.backend, k.luid, k.luid ? unsigned(k.gpu_layers == k.layers) : k.threads};
    });
}

bool backend_fallback(const Candidate& failed, const Candidate& alternate, const Request& r) {
    // Both plans must come from this same single-model search. A device
    // failure cannot authorize a new quality trade or an external program.
    const auto& a = failed.plan;
    const auto& b = alternate.plan;
    const auto pair = profile(a.key.cache, a.key.technique);
    return a.key.luid && !a.moe && !b.moe && !a.advanced && !b.advanced && !alternate.failed &&
        a.target != b.target && package(a.target) && package(b.target) &&
        a.key.build == b.key.build && a.key.model_revision == b.key.model_revision &&
        a.architecture == b.architecture && a.quantization == b.quantization &&
        a.key.context == b.key.context && a.key.sequences == b.key.sequences &&
        a.key.task == b.key.task && a.key.cache == b.key.cache && a.key.technique == b.key.technique &&
        pair && pair->id == Cache::f16 && r.permits(Cache::f16) && (!r.require_gpu || b.key.luid) &&
        (b.status == Support::validated || (!r.validated_only && a.status == Support::experimental &&
                                           b.status == Support::experimental)) &&
        alternate.settings == baseline(b);
}

double cost(const Candidate& c, const Sample& s, Goal goal) {
    return combine(goal, c.plan, s.decode_ms / std::max(1u, s.output - 1), s.first_ms, s.total_ms, s.prompt_ms / std::max(1u, s.input));
}

double regret(Goal goal, double selected, double reference) {
    if (!(reference > 0 && selected > 0 && std::isfinite(reference) && std::isfinite(selected)))
        throw std::invalid_argument("Expected positive finite objective values.");
    const bool maximize = goal == Goal::generation || goal == Goal::prefill || goal == Goal::context;
    return 100 * (maximize ? reference - selected : selected - reference) / reference;
}

bool acceptable(const Candidate& c, const Sample& s, Count tokens) {
    const auto& k = c.plan.key;
    if (!(s.first_ms > 0 && s.total_ms >= s.first_ms && s.total_ms <= 310000 &&
          s.decode_ms > 0 && s.decode_ms <= s.total_ms && s.input && s.output == tokens &&
          tokens < k.context && s.input <= k.context - tokens && s.ws && s.commit &&
          s.prompt_ms > 0 && s.load_ms >= 0 && s.init_ms >= 0 &&
          s.prompt_ms + s.load_ms + s.init_ms <= s.first_ms + .1 &&
          s.output_hash.size() == 64 && s.output_hash.find_first_not_of("0123456789abcdef") == std::string::npos))
        return false;
    const auto& power = k.power;
    if (!power.ac || s.ac_start != int(*power.ac) || s.ac_end != s.ac_start || s.peak_temp >= 800) return false;
    if (!k.luid) return !s.local && !s.shared && !s.max_limit && !s.min_limit;
    if (!s.local || !s.peak_temp || s.min_limit > s.max_limit || !power.gpu_limit_mw) return false;
    const double limit = *power.gpu_limit_mw;
    return limit > 0 && s.min_limit >= .95 * limit && s.max_limit <= 1.05 * limit;
}

namespace {
struct Estimate { double median{}, spread{}, low{}, high{}; };
Estimate estimate(const Candidate& c, Goal goal) {
    std::vector<double> scores;
    for (const auto& sample : c.samples) scores.push_back(cost(c, sample, goal));
    std::sort(scores.begin(), scores.end());
    if (scores.empty()) return {};
    const double center = scores[scores.size()/2];
    return {center, (scores.back() - scores.front()) / center, scores.front(), scores.back()};
}

// The original +/-5% gate applies to every sample. A common device also
// needs compatible ranges across repeats. Do not pool two disjoint regimes.
bool comparable(const Sample& a, const Sample& b, bool same_device) {
    const auto thermal = [](Count t) { return t ? (t >= 700 ? 2 : 1) : 0; };
    if (same_device && a.local && b.local &&
        std::max(a.min_limit, b.min_limit) > std::min(a.max_limit, b.max_limit)) return false;
    return a.output_hash == b.output_hash && a.input == b.input && a.output == b.output &&
           a.ac_start == b.ac_start && (!a.local || !b.local || thermal(a.peak_temp) == thermal(b.peak_temp));
}
double trial_ms(const Candidate& c) {
    // Charge the slowest observed launch when available. No conversion
    // from objective-specific scores (e.g. memory-time) into wall time.
    double observed{};
    for (const auto& s : c.samples) observed = std::max(observed, s.total_ms);
    return std::max({observed, c.forecast.trial, c.trial_floor_ms});
}

double opportunity(const Candidate& c, Goal goal, Count tokens) {
    const auto& f = c.forecast;
    double time = goal == Goal::generation ? f.interval * (tokens - 1)
        : goal == Goal::prefill ? f.prompt : goal == Goal::first ? f.first : f.total;
    for (const auto& s : c.samples) {
        double observed = goal == Goal::generation ? s.decode_ms
            : goal == Goal::prefill ? s.prompt_ms : goal == Goal::first ? s.first_ms : s.total_ms;
        time = std::min(time, observed);
    }
    return time;
}

bool powered(const Candidate& c) {
    const auto& k = c.plan.key;
    return k.power.ac && (!k.luid || k.power.gpu_limit_mw.value_or(0));
}

// Discount the speculative 25% opportunity for uncertain predictions.
// Only remaining identical requests can repay a protected calibration.
double headroom(const Candidate& c, Goal goal, bool compared) {
    const auto noise = estimate(c, goal).spread;
    return std::max(0., (compared ? .05 : .10) - noise);
}

double savings(const Space& space, const Candidate& c, double fraction) {
    const auto per_request = fraction * opportunity(c, space.goal, space.tokens);
    return std::max(0., per_request - space.work.lookup_ms) * (std::max(1u, space.work.requests) - 1);
}

bool explicit_deep(const Space& space, Mode mode) {
    return mode == Mode::deep && space.work.force_calibration;
}
} // namespace

// Only the incumbent against which the winner was ranked may
// substitute for it. Recheck sample agreement even after search.
bool can_revert_moe(const Candidate& chosen, const Candidate& base, Count tokens) {
    if (!chosen.plan.moe || !base.plan.moe || base.failed || base.settings != baseline(base.plan) ||
        chosen.samples.size() != 3 || base.samples.size() != 3 ||
        chosen.plan.key.cache != base.plan.key.cache || chosen.plan.key.context != base.plan.key.context) return false;
    for (const auto& s : chosen.samples) {
        if (!acceptable(chosen, s, tokens)) return false;
        for (const auto& t : base.samples)
            if (!acceptable(base, t, tokens) || !comparable(s, t, chosen.plan.key.luid == base.plan.key.luid))
                return false;
    }
    return true;
}

bool needs_new_history(const Space& space, Mode mode, double remaining_ms) {
    const auto& list = space.candidates;
    if (space.work.resident || mode == Mode::instant ||
        space.tokens < 2 || list.size() < 2 || !powered(list[0])) return false;
    const auto potential = explicit_deep(space, mode) ? remaining_ms
        : savings(space, list[0], headroom(list[0], space.goal, false));
    return std::any_of(list.begin() + 1, list.end(), [&](const Candidate& c) {
        return powered(c) && 3 * (trial_ms(list[0]) + trial_ms(c)) <= std::min(remaining_ms, potential);
    });
}

Decision search(Space& space, Mode mode, const Control& control) {
    auto& list = space.candidates;
    if (list.empty()) throw std::invalid_argument("No feasible configuration.");
    Decision result{};
    auto stop = [&](Stop why) {
        result.stop = why;
        return result;
    };
    if (space.work.resident) return stop(Stop::instant); // no cross-lifecycle evidence
    auto eligible = [&](size_t i) {
        const auto& c = list[i];
        if (c.failed || list[0].failed || c.samples.empty() || list[0].samples.empty()) return false;
        for (const auto& s : c.samples) {
            for (const auto& t : list[0].samples)
                if (!comparable(s, t, c.plan.key.luid == list[0].plan.key.luid)) return false;
            for (const auto& t : c.samples)
                if (!comparable(s, t, true)) return false;
        }
        return true;
    };
    auto rank = [&] {
        if (!eligible(0) || list[0].samples.size() < 3) return;
        const auto initial = estimate(list[0], space.goal);
        size_t winner = 0, best = 0;
        bool compared = false;
        for (size_t i = 1; i < list.size(); ++i) {
            if (!eligible(i) || list[i].samples.size() < 3) continue;
            compared = true;
            auto a = estimate(list[i], space.goal), b = estimate(list[winner], space.goal);
            if (a.median < estimate(list[best], space.goal).median) best = i;
            // Keep the incumbent on overlapping ranges, including memory
            // ties. Efficiency already accounts for memory in its score.
            if (a.high < .95 * b.low) winner = i;
        }
        if (!compared) return;
        result.selected = winner;
        result.observed = best;
        const auto chosen = estimate(list[winner], space.goal);
        result.median_cost = chosen.median;
        result.noise = chosen.spread;
        result.saving_ms = 0;
        if (winner) {
            const auto base = estimate(list[0], Goal::latency);
            const auto faster = estimate(list[winner], Goal::latency);
            if (faster.high < .95 * base.low)
                result.saving_ms = base.median - faster.median;
        }
        result.improvement = 100 * (space.goal == Goal::generation || space.goal == Goal::prefill ? initial.median / chosen.median - 1 :
                                    1 - chosen.median / initial.median);
        result.historical = result.current = false;
        for (const auto& s : list[winner].samples) {
            if (s.historical) result.historical = true;
            else result.current = true;
        }
    };
    for (auto& c : list) {
        std::erase_if(c.samples, [&](const Sample& s) { return !acceptable(c, s, space.tokens); });
        if (c.samples.size() > 3) c.samples.resize(3);
        result.reused += static_cast<Count>(c.samples.size());
    }
    rank();
    if (mode == Mode::instant || space.tokens < 2) return stop(Stop::instant);
    const bool quick = mode == Mode::quick;
    const size_t limit = quick ? 3 : 8;
    const Count ceiling = quick ? 7 : 14;
    if (!powered(list.front())) return stop(Stop::conditions);
    std::vector<size_t> active{0};
    // Recover partial work first. A completed comparison already contributes
    // to rank() and needs no further launches.
    for (bool resume : {true, false}) {
        for (size_t i = 1; i < list.size() && active.size() < limit; ++i) {
            const auto& c = list[i];
            if (c.failed || !powered(c) || resume != !c.samples.empty() ||
                (c.samples.size() == 3 && list[0].samples.size() == 3)) continue;
            if (!resume && c.prediction > list[0].prediction * (quick ? 3. : 5.)) continue;
            active.push_back(i);
        }
    }
    if (active.size() < 2) return stop(Stop::complete);
    auto needed = [&](size_t i) {
        return double(3 - list[i].samples.size()) * trial_ms(list[i]);
    };
    // Cost the cheapest remaining complete comparison. Reserve the slots
    // for it before spending a trial on an extra challenger.
    auto affordable = [&](size_t next) {
        const auto remaining = control.remaining();
        if (control.cancelled()) return Stop::cancelled;
        if (!(remaining > 0)) return Stop::deadline;
        double minimum = std::numeric_limits<double>::infinity();
        for (auto i : active) {
            if (!i || list[i].failed || (list[i].samples.size() == 3 && list[0].samples.size() == 3)) continue;
            const bool extra = next && i != next;
            const auto slots = 6 - list[0].samples.size() - list[i].samples.size() + extra;
            if (slots + result.attempts > ceiling) continue;
            minimum = std::min(minimum, needed(0) + needed(i) + (extra ? trial_ms(list[next]) : 0.));
        }
        const auto& incumbent = list[result.selected];
        result.benefit_fraction = headroom(incumbent, space.goal, result.observed.has_value());
        result.potential_ms = savings(space, incumbent, result.benefit_fraction);
        result.comparison_ms = minimum + (control.spent ? control.spent() : 0.);
        if (minimum > remaining) return Stop::budget;
        if (!explicit_deep(space, mode) && result.comparison_ms > result.potential_ms) return Stop::cost;
        return Stop::complete;
    };
    std::vector<bool> evaluated(list.size());
    std::vector<Count> misses(list.size());
    for (size_t pass = 1; pass <= 3; ++pass) {
        auto queue = active;
        for (size_t pos = 0; pos < queue.size(); ++pos) {
            const auto i = queue[pos];
            auto& c = list[i];
            if (c.failed || c.samples.size() >= pass) continue;
            if (result.attempts >= ceiling) return stop(Stop::budget);
            const auto gate = affordable(i);
            if (gate != Stop::complete) {
                if (i && (gate == Stop::budget || gate == Stop::cost) && affordable(0) == Stop::complete)
                    continue;
                return stop(gate);
            }
            const auto remaining = control.remaining();
            if (!(remaining > 0)) return stop(Stop::deadline);
            ++result.attempts;
            if (misses[i]) ++result.retries;
            const auto trial = control.measure(i, remaining);
            if (trial.sample && !evaluated[i]) {
                evaluated[i] = true;
                ++result.evaluated;
            }
            if (trial.stop == Stop::failure) {
                ++result.failures;
                c.failed = true;
                if (!i) return stop(Stop::failure);
                continue;
            }
            if (trial.stop != Stop::complete && trial.stop != Stop::conditions) return stop(trial.stop);
            if (!trial.sample) return stop(Stop::conditions); // session-wide drift
            const auto& s = *trial.sample;
            // A numerical mismatch cannot be retried into eligibility.
            if (c.plan.moe && !list[0].samples.empty() &&
                s.output_hash != list[0].samples.front().output_hash) {
                c.failed = true;
                ++result.invalid;
                if (!i) return stop(Stop::conditions);
                continue;
            }
            const auto matches = [&](const Candidate& other) {
                return std::all_of(other.samples.begin(), other.samples.end(), [&](const Sample& old) {
                    return comparable(s, old, c.plan.key.luid == other.plan.key.luid);
                });
            };
            if (trial.stop == Stop::conditions || !acceptable(c, s, space.tokens) ||
                !matches(c) || !matches(list[0])) {
                ++result.invalid;
                if (s.peak_temp >= 800 || s.ac_start != s.ac_end || result.invalid >= 2)
                    return stop(Stop::conditions);
                // Sample another backend before one bounded retry. Do
                // not mark an otherwise viable configuration unusable.
                if (!misses[i]++) queue.push_back(i);
                continue;
            }
            misses[i] = 0;
            if (control.record) control.record(c, s);
            c.samples.push_back(s);
            rank();
            if (!i && !eligible(i)) return stop(Stop::conditions);
        }
        std::erase_if(active, [&](size_t i) { return !eligible(i) || list[i].samples.size() < pass; });
        if (active.size() < 2) return stop(result.failures ? Stop::failure : Stop::conditions);
        if (pass == 1) {
            std::stable_sort(active.begin() + 1, active.end(), [&](size_t a, size_t b) {
                return estimate(list[a], space.goal).median < estimate(list[b], space.goal).median;
            });
            active.resize(std::min<size_t>(active.size(), quick ? 2 : 3));
        }
        if (pass == 2 && std::all_of(active.begin() + 1, active.end(), [&](size_t i) {
                return estimate(list[i], space.goal).median >= estimate(list[result.selected], space.goal).median * .97;
            })) return stop(Stop::insignificant);
    }
    return stop(Stop::complete);
}

std::string_view reason(Stop s) {
    switch (s) {
    case Stop::cost: return "unlikely to recover calibration cost";
    case Stop::budget: return "insufficient budget for a reliable comparison";
    case Stop::resources: return "resource availability changed";
    case Stop::instant: return "no calibration";
    case Stop::complete: return "search complete";
    case Stop::insignificant: return "no material improvement";
    case Stop::deadline: return "time budget reached";
    case Stop::cancelled: return "cancelled";
    case Stop::conditions: return "incompatible output or operating conditions";
    default: return "trial failed";
    }
}

std::string_view objective(Goal g) {
    switch (g) {
    case Goal::generation: return "generation throughput";
    case Goal::prefill: return "prompt throughput";
    case Goal::first: return "time to first token";
    case Goal::latency: return "end-to-end latency";
    case Goal::context: return "largest feasible context";
    case Goal::efficiency: return "memory efficiency";
    case Goal::responsive: return "foreground responsiveness";
    default: return "balanced latency";
    }
}
} // namespace miqos::optimization
