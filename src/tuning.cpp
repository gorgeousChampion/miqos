#include "tuning.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace miqos::execution {
namespace {
using namespace std::chrono;
using Clock = steady_clock;

HardwareProfile fresh(const Options& o, const Request& r) {
    auto result = parent_snapshot(!r.limits.gpu.cap_bytes ? GpuProbe::passive :
                                  o.telemetry ? GpuProbe::include_nvml : GpuProbe::windows);
    if (auto* error = std::get_if<HardwareError>(&result))
        throw std::runtime_error(error->message + " (Windows " + std::to_string(error->system_error) + ")");
    return std::get<HardwareProfile>(std::move(result));
}

void describe(const opt::Candidate& c) {
    const auto& k = c.plan.key;
    std::cout << k.backend << ", " << k.threads << (k.threads == 1 ? " thread, " : " threads, ") << k.context << " context, "
              << k.gpu_layers << " GPU blocks, " << k.cache << (k.cache_on_device ? " device KV" : " host KV")
              << ", batch " << c.settings.batch << "/" << c.settings.micro
              << ", flash " << (c.settings.flash ? "on" : "off") << ", affinity " << c.settings.affinity;
    if (c.settings.loading != opt::Loading::copy) std::cout << ", memory " << opt::name(c.settings.loading);
    if (c.plan.moe) std::cout << ", CPU expert prefix " << k.cpu_expert_layers;
    if (k.luid) std::cout << ", LUID " << *k.luid;
}

// Outward-rounded scale hints, not measured confidence intervals.
void band(const char* field, double value) {
    if (value > 0 && std::isfinite(value))
        std::cout << ' ' << field << '=' << std::exp2(std::floor(std::log2(value)) - 1)
                  << ".." << std::exp2(std::ceil(std::log2(value)) + 1);
}

void forecast(const opt::Candidate& c) {
    const auto& f = c.forecast;
    std::cout << "  Cold heuristic (high uncertainty)";
    band("init_ms", f.init);
    band("load_ms", f.load);
    band("prefill_tok_s", 1000. * f.inputs / f.prompt);
    if (c.plan.target == Target::vulkan && !c.plan.measured)
        std::cout << " first_ms=unknown total_ms=unknown (first GPU pipeline setup unmeasured)";
    else {
        band("first_ms", f.first);
        band("total_ms", f.total);
    }
    band("decode_tok_s", 1000. / f.interval);
    const auto m = opt::loading_need(c.plan, c.settings.loading).value_or(c.plan.allocation);
    std::cout << " host_bytes=" << m.host_bytes << " local_bytes=" << m.local_bytes
              << " shared_bytes=" << m.non_local_bytes << '\n';
}

void explain_search(const opt::Space& space, const opt::Decision& result, double duration, bool details) {
    const auto& c = space.candidates[result.selected];
    std::cout << "Optimizing for " << opt::objective(space.goal) << ". ";
    if (!result.observed) std::cout << "Using a hardware estimate. No conclusive comparison.";
    else {
        std::cout << (result.current && result.historical ? "New and saved" :
                      result.current ? "Current" : "Saved") << " measurements, "
                  << (result.noise > .2 || (c.plan.key.luid && !c.plan.key.power.gpu_limit_mw)
                      ? "low" : "moderate") << " timing confidence. ";
        if (result.selected) std::cout << "Selected a measured alternative within your limits.";
        else std::cout << "Kept the initial plan.";
    }
    std::cout << " Search ended (" << opt::reason(result.stop) << ").\n";
    if (!result.observed && space.goal == opt::Goal::generation && !c.plan.key.luid)
        std::cout << "Thread selection accounts for memory bandwidth saturation and synchronization.\n";
    else if (!result.observed && c.plan.key.luid)
        std::cout << "The estimate includes backend startup, placement and work on the host.\n";
    if (result.saving_ms > 0 && result.current && !result.historical)
        std::cout << "Estimated search recovery after about " << std::ceil(duration / result.saving_ms)
                  << " equivalent worker requests, excluding future lookup costs.\n";
    else if (result.attempts)
        std::cout << "Request-level break-even is unestablished.\n";
    if (space.excluded) std::cout << "Ruled out " << space.excluded
        << " settings that exceeded the limits or did not meet the requirements.\n";
    if (opt::baseline(c.plan).flash) std::cout << "Flash Attention required by the value cache.\n";
    else if (c.settings.flash) std::cout << "Using Flash Attention after matching the reference output.\n";
    if (c.settings.affinity) std::cout << "Using a measured subset of CPU cores.\n";
    std::cout << "Backend choice " << c.plan.key.backend << ". ";
    if (result.selected && result.observed)
        std::cout << "Comparable trials cleared the improvement threshold.\n";
    else if (result.observed)
        std::cout << "No measured alternative cleared the improvement threshold.\n";
    else
        std::cout << "Best estimated fit for " << opt::objective(space.goal)
                  << " within the available memory and core limits.\n";
    if (!details) return;
    std::vector<std::string> seen{c.plan.key.backend};
    for (const auto& other : space.candidates) {
        const auto& id = other.plan.key.backend;
        if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;
        seen.push_back(id);
        std::cout << "Alternative " << id << ". ";
        if (other.failed) std::cout << "Leading configuration failed eligibility or execution checks.\n";
        else if (!result.observed) std::cout << "No verified advantage over the initial estimate.\n";
        else std::cout << "No qualifying improvement over the selected configuration.\n";
    }
    std::cout << "Optimizer generated=" << space.generated << " hard_rejected=" << space.excluded
              << " retained=" << space.candidates.size() << " attempts=" << result.attempts
              << " evaluated=" << result.evaluated << " reused=" << result.reused
              << " elapsed_ms=" << duration << " selected=" << result.selected;
    if (result.observed) std::cout << " observed=" << *result.observed << " median_cost=" << result.median_cost
        << " relative_range=" << result.noise << " improvement_pct=" << result.improvement;
    std::cout << "\nCalibration expected_requests=" << space.work.requests
              << " invalid=" << result.invalid << " failures=" << result.failures << " retries=" << result.retries
              << " explicit=" << space.work.force_calibration
              << " remaining_requests=" << (space.work.requests - 1)
              << " lookup_ms=" << space.work.lookup_ms
              << " opportunity_pct=" << result.benefit_fraction * 100;
    band("comparison_ms", result.comparison_ms);
    band("potential_saving_ms", result.potential_ms);
    if (result.reused) std::cout << " comparison=" << (result.observed ? "verified" : "insufficient-or-incomparable");
    std::cout << "\nSelected ";
    describe(c);
    std::cout << '\n';
    for (size_t i = 0; i < space.candidates.size(); ++i) {
        const auto& candidate = space.candidates[i];
        if (i >= 8 && candidate.samples.empty()) continue;
        std::cout << "Candidate " << i << " relative_cost="
                  << std::round(100 * candidate.prediction / space.candidates.front().prediction) / 100 << " ";
        describe(candidate);
        std::cout << '\n';
        forecast(candidate);
        for (const auto& s : candidate.samples)
            std::cout << "  " << (s.historical ? "saved" : "current") << " first_ms=" << s.first_ms
                      << " init_ms=" << s.init_ms << " load_ms=" << s.load_ms << " prompt_ms=" << s.prompt_ms
                      << " total_ms=" << s.total_ms << " decode_ms=" << s.decode_ms
                      << " tok_s=" << (s.output-1)*1000./s.decode_ms << " ws=" << s.ws << " local=" << s.local
                      << " shared=" << s.shared << " commit=" << s.commit << " limit_min_mW=" << s.min_limit
                      << " limit_max_mW=" << s.max_limit << " peak_mW=" << s.peak_power
                      << " max_deciC=" << s.peak_temp << " min_MHz=" << s.min_clock << " max_MHz=" << s.max_clock << '\n';
    }
    for (const auto& rejected : space.rejected)
        std::cout << "Excluded " << rejected.subject << ". " << rejected.reason << '\n';
}

bool fits(const HardwareProfile& h, const Request& r, const Plan& p, opt::Loading loading = opt::Loading::copy) {
    const auto resources = budget_resources(h, r.limits);
    const auto& a = p.allocation;
    const auto physical = opt::loading_need(p, loading);
    if (!physical || !resources.fits(*physical) || h.cpu.physical_cores < p.key.threads ||
        r.reserve_cores > h.cpu.physical_cores - p.key.threads) return false;
    // Match the worker's private commit ceiling including WDDM backing.
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    auto remaining = std::min<Bytes>(r.limits.ram.cap_bytes, status.ullAvailPageFile);
    for (Bytes bytes : {a.host_bytes, a.local_bytes, a.non_local_bytes}) {
        if (bytes > remaining) return false;
        remaining -= bytes;
    }
    return true;
}
} // namespace

int optimize(const HardwareProfile& hw, const Request& r, const Options& o, const Model& model, HANDLE file,
             const Registry& registry, std::span<const Acceleration> proof, const Prepare& prepare,
             const Cancel& cancelled, std::stop_token stop) {
    const auto start = Clock::now();
    const auto mode = o.optimization.mode;
    const auto duration = o.optimization.seconds ? o.optimization.seconds : mode == opt::Mode::quick ? 30 : 120;
    const auto deadline = start + seconds(duration);
    const auto remaining = [&] { return std::chrono::duration<double,std::milli>(deadline - Clock::now()).count(); };
    const auto elapsed = [&] { return std::chrono::duration<double,std::milli>(Clock::now() - start).count(); };
    const auto abort = [&] { return cancelled() || (mode != opt::Mode::instant && remaining() <= 0); };
    if (r.experimental_moe)
        std::cout << "Experimental static MoE. Answers can change with placement. Quality is unverified. "
                     "Only CPU and CUDA with uncompressed F16 cache are eligible.\n";
    if (o.capacity) {
        std::cout << "Model-declared context " << model.info.attention.context.value_or(0)
                  << ". Adapter policy ceiling 1048576, one sequence. Backend allocation unverified.\n"
                  << "Prompt input is limited to 1 MiB of UTF-8. Tokenization is model-specific.\n"
                  << "Estimates include " << o.tokens << " reply tokens. Empirical and retrieval limits unknown.\n";
        bool found = false;
        for (const auto& format : profiles) {
            if (!r.permits(format.id)) continue;
            auto query = r;
            query.fixed_cache = format.id;
            const auto result = opt::generate(hw, model, query, registry, proof, opt::Goal::context, {1, o.tokens});
            std::cout << format.label << "  ";
            if (result.candidates.empty()) {
                std::cout << "No eligible placement at required context.\n";
                if (o.details) for (const auto& e : result.rejected)
                    std::cout << "  " << e.subject << ". " << e.reason << '\n';
                continue;
            }
            found = true;
            const auto& best = result.candidates.front();
            const auto maximum = best.plan.key.context;
            std::cout << "Estimated memory-feasible maximum within request " << maximum
                      << " (prompt up to " << maximum - o.tokens << "). ";
            describe(best);
            std::cout << "\n  Representative lengths in range";
            for (Count n = 4096; n < maximum; n *= 2)
                if (n >= r.context) std::cout << ' ' << n;
            std::cout << ' ' << maximum;
            std::cout << '\n';
            if (o.details) std::cout << explain(best.plan, query, true, true);
        }
        if (!found) std::cerr << "No compatible capacity estimate. Check consent, context, budgets and backend.\n";
        return found ? 0 : 1;
    }
    const auto length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, o.prompt.data(),
                                           static_cast<int>(o.prompt.size()), nullptr, 0, nullptr, nullptr);
    if (length <= 0 || static_cast<Count>(length) > prompt_limit) throw std::runtime_error("Invalid or oversized prompt.");
    const opt::Work work{static_cast<Count>(length), o.tokens, o.optimization.requests, false,
                         o.optimization.force_calibration};
    auto space = opt::generate(hw, model, r, registry, proof, o.optimization.goal, work);
    auto& list = space.candidates;
    const auto before = list.size();
    std::erase_if(list, [&](const auto& c) { return !fits(hw, r, c.plan, c.settings.loading); });
    opt::diversify(space);
    space.excluded += before - list.size();
    if (list.empty()) {
        for (const auto& e : space.rejected) std::cerr << e.subject << ". " << e.reason << '\n';
        if (before) std::cerr << "Insufficient RAM or private commit allowance including graphics backing.\n";
        else std::cerr << "No compatible plan meets the request. Check model, installed packages and limits.\n";
        return 1;
    }
    if (mode != opt::Mode::instant && (work.requests > 1 || work.force_calibration))
        std::cout << "Calibration budget " << duration << " seconds. Ctrl+C cancels.\n" << std::flush;
    const bool create = !o.profile_check && opt::needs_new_history(space, mode, remaining());
    const auto lookup = elapsed();
    const auto history = open_history(o, hw, r, model, file, abort, create);
    if (!o.recalibrate_id.empty() && !history.focus(space, hw, o.recalibrate_id))
        throw std::runtime_error("Requested profile unavailable for this model, workload or hardware.");
    history.restore(space, hw, r.limits, abort, o.details || o.profile_check);
    space.work.lookup_ms = elapsed() - lookup;
    if (o.details || o.profile_check) {
        const auto& t = history.time;
        std::cout << "Profile lookup_ms=" << space.work.lookup_ms << " model_sha_ms=" << t.model
                  << " executable_sha_ms=" << t.executable << " files_ms=" << t.files
                  << " decrypt_ms=" << t.decrypt << " parse_ms=" << t.parse << " eligibility_ms=" << t.evaluate
                  << " other_ms=" << std::max(0.,space.work.lookup_ms-t.model+o.model_verified_ms-t.executable-t.files-t.decrypt-t.parse-t.evaluate)
                  << '\n';
    }
    if (o.profile_check) {
        if (cancelled()) return 1;
        const auto check = opt::search(space, opt::Mode::instant, {});
        explain_search(space, check, elapsed(), o.details);
        return 0;
    }
    if (create && history.identity.empty() && !abort()) {
        std::cerr << "History unavailable. Cannot amortize trials across requests.\n";
        space.work.requests = 1;
        space.work.force_calibration = false;
    }
    bool save_enabled = !history.identity.empty();
    bool incumbent_init_failure = false;
    auto measure = [&](size_t i, double) -> opt::Trial {
        auto& c = list[i];
        auto current = fresh(o, r);
        if (cancelled()) return {{}, opt::Stop::cancelled};
        if (remaining() <= 0) return {{}, opt::Stop::deadline};
        if (!fits(current, r, c.plan, c.settings.loading)) return {{}, opt::Stop::resources};
        if (current.ac_power != hw.ac_power || current.cpu.limit_mhz != hw.cpu.limit_mhz)
            return {{}, opt::Stop::conditions};
        auto j = prepare(current, c.plan, r, c.settings.loading);
        j.trial = true;
        j.settings = c.settings;
        Observation trial{deadline, {}};
        bool init_failure{};
        if (supervise(j, stop, nullptr, &trial, true, nullptr, &init_failure)) {
            if (cancelled()) return {{}, opt::Stop::cancelled};
            if (trial.expired) return {{}, opt::Stop::deadline};
            if (init_failure) {
                incumbent_init_failure = i == 0;
                for (auto& other : list)
                    if (other.plan.target == c.plan.target) other.failed = true;
            }
            c.failed = true;
            return {{}, opt::Stop::failure};
        }
        const auto& sample = trial.sample;
        if (sample.peak_temp >= 800) throw std::runtime_error("Temperature stop. Wait for the system to cool.");
        if (cancelled()) return {{}, opt::Stop::cancelled};
        if (!opt::acceptable(c, sample, o.tokens)) {
            if (o.details) std::cout << "Unranked trial " << i << " input=" << sample.input << " output="
                << sample.output << " limit_min_mW=" << sample.min_limit << " limit_max_mW=" << sample.max_limit
                << " max_deciC=" << sample.peak_temp << '\n';
            return {sample, opt::Stop::conditions};
        }
        return {sample};
    };
    auto record = [&](const opt::Candidate& c, const opt::Sample& sample) {
        if (save_enabled && !history.save(c, sample, hw)) {
            save_enabled = false;
            space.work.requests = 1;
            space.work.force_calibration = false;
            std::cerr << "Could not save calibration evidence. No further trials.\n";
        }
    };
    const auto decision = opt::search(space, mode, {remaining, cancelled, measure, record, elapsed});
    if (list.front().failed && !incumbent_init_failure) {
        std::cerr << "Reference execution failed. No safe automatic retry.\n";
        return 1;
    }
    if (!incumbent_init_failure) explain_search(space, decision, elapsed(), o.details);
    if (cancelled() || decision.stop == opt::Stop::cancelled) return 1;
    auto current = fresh(o, r);
    // A measured peak can tighten the plan. A high-water mark cannot
    // replace current availability, nor reduce any modeled component.
    for (auto& c : list) {
        auto& use = c.plan.allocation;
        for (const auto& s : c.samples) {
            use.host_bytes = std::max(use.host_bytes, s.ws);
            use.local_bytes = std::max(use.local_bytes, s.local);
            use.non_local_bytes = std::max(use.non_local_bytes, s.shared);
        }
    }
    auto selected = decision.selected;
    const auto& original = list[selected].plan;
    const auto matches = [&](const opt::Candidate& candidate) {
        const auto& p = candidate.plan;
        // No quality-validated cross-placement fallback exists yet.
        // A measured winner may revert to its comparable baseline.
        if (original.moe && &candidate != &list[decision.selected] &&
            (!decision.observed || &candidate != &list.front() ||
             !opt::can_revert_moe(list[decision.selected], candidate, space.tokens))) return false;
        if (!original.moe && p.target != original.target &&
            !opt::backend_fallback(list[decision.selected], candidate, r)) return false;
        if (incumbent_init_failure && (o.fixed_backend || !opt::backend_fallback(list.front(), candidate, r)))
            return false;
        return !candidate.failed && p.key.cache == original.key.cache && p.key.context == original.key.context &&
               fits(current, r, p, candidate.settings.loading);
    };
    unsigned fallbacks = 0;
    const auto still_valid = [&](const opt::Candidate& c) {
        if (!c.plan.key.luid) return true;
        for (const auto& g : hw.gpu.adapters) {
            if (g.adapter_luid != c.plan.key.luid) continue;
            return std::all_of(c.samples.begin(), c.samples.end(), [&](const auto& s) {
                return classify(c, s, space.tokens, current, g.telemetry.enforced_mw.value_or(0),
                                g.telemetry.temperature_deci_c.value_or(0)) == Evidence::strict;
            });
        }
        return false;
    };
    if (incumbent_init_failure || !matches(list[selected]) || (decision.observed && (operating_identity(hw) != operating_identity(current)
        || !still_valid(list[0]) || !still_valid(list[selected])))) {
        const auto it = std::find_if(list.begin(), list.end(), [&](const auto& c) {
            return (!original.moe || &c == &list.front()) &&
                   c.settings == opt::baseline(c.plan) && matches(c);
        });
        if (it == list.end()) {
            std::cerr << "No safe fallback remains under current conditions.\n";
            return 1;
        }
        selected = it - list.begin();
        ++fallbacks;
        if (incumbent_init_failure)
            std::cerr << "GPU initialization failed during calibration. Switching once to "
                      << it->plan.key.backend << " after fresh checks.\n";
        else std::cout << "Conditions changed. Using a freshly checked estimate.\n";
    }
    bool unavailable = false, gpu_init_failed = false;
    auto launch = [&](const HardwareProfile& profile, const Request& policy, const opt::Candidate& c, Bytes* reduced) {
        auto j = prepare(profile, c.plan, policy, c.settings.loading);
        j.settings = c.settings;
        std::cout << explain(c.plan, policy, o.details, true);
        if (c.settings.loading == opt::Loading::mapped)
            std::cout << "Using a measured file mapping. RAM allowance covers the entire file.\n";
        else if (c.settings.loading == opt::Loading::pageable)
            std::cout << "Using measured pageable CUDA transfers. CPU weights remain pageable.\n";
        else if (o.details)
            std::cout << "Keeping ordinary loading. No eligible memory alternative won this selection.\n";
        if (c.plan.moe) {
            const auto& k = c.plan.key;
            std::cout << "Using " << k.gpu_layers << " GPU blocks and " << k.cpu_expert_layers
                      << " blocks with CPU experts. "
                      << (k.cpu_expert_layers > k.layers - k.gpu_layers
                          ? "Keeping routed experts in RAM saves GPU memory but adds transfers."
                          : "Keeping experts with their blocks avoids extra CPU round trips.")
                      << " Faster trials with different first logits or responses cannot replace the estimate.\n";
        }
        if (o.details) {
            std::cout << "Execution fallbacks=" << fallbacks << " ";
            describe(c);
            std::cout << '\n';
        }
        std::cout << "Verifying engine and resources before loading...\n" << std::flush;
        return cancelled() ? 1 : supervise(j, stop, reduced, nullptr, true, &unavailable, &gpu_init_failed);
    };
    const auto& chosen = list[selected];
    Bytes reduced{};
    const int code = launch(current, r, chosen, &reduced);
    if (code && unavailable && !fallbacks && !cancelled() && decision.observed) {
        current = fresh(o, r);
        const auto& base = list.front();
        if (base.settings == opt::baseline(base.plan) && base.plan.key == chosen.plan.key && matches(base)) {
            ++fallbacks;
            std::cerr << "Memory capability changed before loading. Retrying the copy incumbent once.\n";
            return launch(current, r, base, nullptr);
        }
    }
    if (!code || fallbacks || chosen.plan.moe || cancelled()) return code;
    auto switch_backend = [&](bool cpu_only) {
        if (o.fixed_backend || cancelled()) return code;
        current = fresh(o, r);
        for (const auto& c : list) {
            if ((cpu_only && c.plan.key.luid) || !opt::backend_fallback(chosen, c, r) || !matches(c)) continue;
            ++fallbacks;
            std::cerr << "Switching once from " << chosen.plan.key.backend << " to " << c.plan.key.backend
                      << " after fresh resource checks. Context and F16 precision preserved.\n";
            return launch(current, r, c, nullptr);
        }
        std::cerr << "No eligible alternate backend. Check drivers, package files and free memory.\n";
        return code;
    };
    if (gpu_init_failed) return switch_backend(false);
    if (!reduced) return code;
    auto retry = r;
    retry.require_gpu = true;
    retry.fixed_cache = profile(chosen.plan.key.cache, chosen.plan.key.technique)->id;
    retry.context = retry.preferred_context = chosen.plan.key.context;
    retry.limits.gpu.cap_bytes = std::min(reduced, r.limits.gpu.cap_bytes);
    retry.max_gpu_blocks = chosen.plan.key.gpu_layers - 1;
    current = fresh(o, retry);
    auto lower = opt::generate(current, model, retry, registry, proof, o.optimization.goal, work);
    for (const auto& c : lower.candidates) {
        if (c.plan.target != chosen.plan.target || c.plan.key.luid != chosen.plan.key.luid ||
            c.settings != opt::baseline(c.plan) || !matches(c) || !fits(current, retry, c.plan)) continue;
        ++fallbacks;
        std::cerr << "GPU allowance fell before loading. Retrying once with fewer GPU blocks.\n";
        return launch(current, retry, c, nullptr);
    }
    return switch_backend(true);
}
} // namespace miqos::execution
