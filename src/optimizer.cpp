#include "optimizer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace miqos::optimization {
namespace {
double resource(const Plan& p) {
    const auto& m = p.allocation;
    return double(m.host_bytes) + double(m.local_bytes) + double(m.non_local_bytes);
}

double combine(Goal goal, const Plan& p, double interval, double first, double total) {
    switch (goal) {
    case Goal::generation: return interval;
    case Goal::first: return first;
    case Goal::context: // Context is maximized first, then latency.
    case Goal::latency: return total;
    case Goal::efficiency: return total * (resource(p) / mib);
    case Goal::responsive: return total * (1 + p.pressure) * (1 + p.key.threads / 16.);
    default: return .7 * total + .3 * first;
    }
}

// A dimensionless roofline-inspired prior. Avoid false precision when
// bus speed, boost, cache locality or sustained clocks are unknown.
double predict(const HardwareProfile& h, const Plan& p, Work w, Goal goal) {
    const auto& k = p.key;
    const auto& cpu = h.cpu;
    const auto fast = cpu.core_classes.size() > 1 ? cpu.core_classes.rbegin()->second : cpu.physical_cores;
    const double threads = std::min(fast, k.threads) + .5 * (k.threads - std::min(fast, k.threads));
    double host = std::sqrt(std::min(threads, 16.));
    if (cpu.limit_mhz && cpu.max_mhz && *cpu.max_mhz)
        host *= std::clamp(double(*cpu.limit_mhz) / *cpu.max_mhz, .25, 1.);
    double device = p.integrated ? 4. : 10.;
    if (k.power.gpu_max_bandwidth_bps)
        device = std::clamp(double(*k.power.gpu_max_bandwidth_bps) / 32e9, 2., 40.);
    if (k.power.gpu_limit_mw)
        device *= std::clamp(std::sqrt(double(*k.power.gpu_limit_mw) / 100000), .55, 1.5);
    if (h.platform == Platform::mobile && h.ac_power == false) device *= .75;
    const double fraction = double(k.gpu_layers) / std::max(1u, k.layers);
    // Account for host attention and crossings, even with all weights offloaded.
    const double split = k.luid && (!k.cache_on_device || fraction < 1) ? .04 : 0;
    const double attention = k.luid && !k.cache_on_device ? .08 : 0;
    // Even full offload requires host submission, staging and sampling.
    // Without that term one thread always wins every full GPU prior.
    const double decode = (1 - fraction + .02 * fraction) / host + fraction / device
                        + split + attention + .001 * k.threads;
    const double startup = k.luid ? 2. + 1. / host : .5;
    const double first = startup + decode * (1 + w.prompt_bytes / 16.);
    return combine(goal, p, decode, first, first + decode * (w.tokens - 1));
}

bool order(const Candidate& a, const Candidate& b) {
    if (a.prediction != b.prediction) return a.prediction < b.prediction;
    if (resource(a.plan) != resource(b.plan)) return resource(a.plan) < resource(b.plan);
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

Space generate(const HardwareProfile& h, const Model& model, const Request& r, const Registry& registry,
               std::span<const Acceleration> proof, Goal goal, Work work) {
    Space space{};
    space.goal = goal;
    space.tokens = work.tokens;
    if (!work.prompt_bytes || !work.tokens || work.tokens > 2048 || work.tokens >= r.context ||
        !r.context || r.context > 1048576 || (r.preferred_context && r.preferred_context < r.context) ||
        r.preferred_context > 1048576 || r.sequences != 1 || r.reserve_cores >= h.cpu.physical_cores) {
        space.rejected.push_back({"Request", "Check required context, response, conversation and core reservations."});
        return space;
    }
    const auto cores = h.cpu.physical_cores;
    const auto fast = h.cpu.core_classes.size() > 1 ? h.cpu.core_classes.rbegin()->second : cores;
    // Reserve-only reductions, never increase the user's CPU allowance.
    std::vector<Count> reservations{r.reserve_cores};
    for (Count n : {fast, std::max(1u, fast / 2), 1u})
        if (n < cores && cores - n > reservations.back()) reservations.push_back(cores - n);

    using Group = std::tuple<std::string, std::optional<Bytes>, Count, std::string, bool, bool, Count>;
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
                if (r.priority == Priority::quality && p.advanced) { ++space.excluded; return; }
                any = true;
                if (probe_only) return;
                // Retain a representative per family, including a lower split
                // for refinement. Never materialize the placement product.
                Group group{k.backend, k.luid, k.threads, k.cache, k.cache_on_device,
                            k.gpu_layers * 4ULL < k.layers * 3ULL, k.context};
                Candidate c{p, {}, predict(h, p, work, goal), {}};
                if (p.advanced) c.prediction *= 1.05;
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
            list.push_back({seed.plan, settings, seed.prediction * 1.01, {}});
        };
        if (seed.plan.target == Target::external) continue;
        for (const auto& b : registry.backends) if (b.id == k.backend) {
            if (b.tune_flash && k.luid && k.cache_on_device && k.gpu_layers == k.layers && !seed.plan.advanced)
                add({128, 128, true});
            if (b.tune_batch && work.prompt_bytes > 64 && ctx >= 128) {
                add({128, 64});
                add({64, 64});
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
    // Keep the heuristic seed first. Interleave the best other backends
    // with refinements to avoid spending the whole budget on one adapter.
    std::stable_sort(list.begin() + 1, list.end(), order);
    size_t next = 1;
    for (size_t i = 1; i < list.size(); ++i) {
        const auto& k = list[i].plan.key;
        if (std::none_of(list.begin(), list.begin() + next, [&](const Candidate& c) {
            return c.plan.key.backend == k.backend && c.plan.key.luid == k.luid;
        })) {
            std::rotate(list.begin() + next, list.begin() + i, list.begin() + i + 1);
            ++next;
        }
    }
    return space;
}

double cost(const Candidate& c, const Sample& s, Goal goal) {
    return combine(goal, c.plan, s.decode_ms / std::max(1u, s.output - 1), s.first_ms, s.total_ms);
}

double regret(Goal goal, double selected, double reference) {
    if (!(reference > 0 && selected > 0 && std::isfinite(reference) && std::isfinite(selected)))
        throw std::invalid_argument("Expected positive finite objective values.");
    const bool maximize = goal == Goal::generation || goal == Goal::context;
    return 100 * (maximize ? reference - selected : selected - reference) / reference;
}

bool acceptable(const Candidate& c, const Sample& s, Count tokens) {
    const auto& k = c.plan.key;
    if (!(s.first_ms > 0 && s.total_ms >= s.first_ms && s.total_ms <= 310000 &&
          s.decode_ms > 0 && s.decode_ms <= s.total_ms && s.input && s.output == tokens &&
          tokens < k.context && s.input <= k.context - tokens && s.ws && s.commit &&
          s.output_hash.size() == 64 && s.output_hash.find_first_not_of("0123456789abcdef") == std::string::npos))
        return false;
    const auto& power = k.power;
    if (!power.ac || s.ac_start != int(*power.ac) || s.ac_end != s.ac_start || s.peak_temp >= 800) return false;
    if (!k.luid) return !s.local && !s.shared && !s.max_limit && !s.min_limit;
    if (!s.local || s.min_limit > s.max_limit) return false;
    if (!power.gpu_limit_mw) return !s.max_limit && !s.historical;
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

bool comparable(const Sample& a, const Sample& b) {
    const auto thermal = [](Count t) { return t ? (t >= 700 ? 2 : 1) : 0; };
    return a.output_hash == b.output_hash && a.input == b.input && a.output == b.output &&
           a.ac_start == b.ac_start && (!a.local || !b.local || thermal(a.peak_temp) == thermal(b.peak_temp));
}
} // namespace

Decision search(Space& space, Mode mode, const Control& control) {
    auto& list = space.candidates;
    if (list.empty()) throw std::invalid_argument("No feasible configuration.");
    Decision result{};
    auto stop = [&](Stop why) {
        result.stop = why;
        return result;
    };
    auto eligible = [&](size_t i) {
        const auto& c = list[i];
        return !c.failed && !c.samples.empty() && !list[0].samples.empty() &&
            std::all_of(c.samples.begin(), c.samples.end(), [&](const Sample& s) {
                return comparable(s, list[0].samples.front()) && comparable(s, c.samples.front());
            });
    };
    auto rank = [&] {
        if (!eligible(0) || list[0].samples.size() < 3) return;
        const auto initial = estimate(list[0], space.goal);
        size_t winner = 0, best = 0;
        for (size_t i = 1; i < list.size(); ++i) {
            if (!eligible(i) || list[i].samples.size() < 3) continue;
            auto a = estimate(list[i], space.goal), b = estimate(list[winner], space.goal);
            if (a.median < estimate(list[best], space.goal).median) best = i;
            const double noise = std::max({.05, a.spread, b.spread});
            const bool tie = std::abs(a.median / b.median - 1) <= .05;
            // Even widely varying costs can give a consistent ordering
            // when the worst challenger beats the best incumbent.
            if (a.high < .95 * b.low ||
                (a.median < b.median * (1 - noise) && a.spread <= .20) ||
                (tie && a.median <= initial.median * 1.05 && a.spread <= .10 && a.spread <= b.spread + .02 &&
                 resource(list[i].plan) < resource(list[winner].plan))) winner = i;
        }
        result.selected = winner;
        result.observed = best;
        const auto chosen = estimate(list[winner], space.goal);
        result.median_cost = chosen.median;
        result.noise = chosen.spread;
        result.improvement = 100 * (space.goal == Goal::generation ? initial.median / chosen.median - 1 :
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
    const size_t limit = mode == Mode::quick ? 3 : 8;
    std::vector<size_t> active;
    for (size_t i = 0; i < list.size() && active.size() < limit; ++i) {
        if (!i || list[i].prediction <= list.front().prediction * (mode == Mode::quick ? 1.6 : 3.))
            active.push_back(i);
    }
    if (active.size() < 2) return stop(Stop::complete);
    std::vector<bool> evaluated(list.size());
    for (size_t pass = 1; pass <= 3; ++pass) {
        for (auto i : active) {
            auto& c = list[i];
            if (c.samples.size() >= pass) continue;
            if (control.cancelled()) return stop(Stop::cancelled);
            const auto remaining = control.remaining();
            if (!(remaining > 0)) return stop(Stop::deadline);
            ++result.attempts;
            const auto trial = control.measure(i, remaining);
            if (trial.sample && !evaluated[i]) {
                evaluated[i] = true;
                ++result.evaluated;
            }
            if (trial.stop != Stop::complete) return stop(trial.stop);
            if (!trial.sample || !acceptable(c, *trial.sample, space.tokens)) return stop(Stop::conditions);
            c.samples.push_back(*trial.sample);
            rank();
            if (!i && !eligible(i)) return stop(Stop::conditions);
        }
        std::erase_if(active, [&](size_t i) { return !eligible(i); });
        if (active.size() < 2) return stop(Stop::conditions);
        if (pass == 1) {
            std::stable_sort(active.begin() + 1, active.end(), [&](size_t a, size_t b) {
                return estimate(list[a], space.goal).median < estimate(list[b], space.goal).median;
            });
            active.resize(std::min<size_t>(active.size(), mode == Mode::quick ? 2 : 3));
        }
        if (pass == 2 && std::all_of(active.begin() + 1, active.end(), [&](size_t i) {
                return estimate(list[i], space.goal).median >= estimate(list[0], space.goal).median * .97 &&
                       resource(list[i].plan) >= resource(list[0].plan);
            })) return stop(Stop::insignificant);
        std::reverse(active.begin() + 1, active.end());
    }
    return stop(Stop::complete);
}

std::string_view reason(Stop s) {
    switch (s) {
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
    case Goal::first: return "time to first token";
    case Goal::latency: return "end-to-end latency";
    case Goal::context: return "largest feasible context";
    case Goal::efficiency: return "memory efficiency";
    case Goal::responsive: return "foreground responsiveness";
    default: return "balanced latency";
    }
}
} // namespace miqos::optimization
