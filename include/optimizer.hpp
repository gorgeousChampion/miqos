#pragma once
#include "recommend.hpp"

namespace miqos::optimization {
using namespace planning;

enum class Mode { instant, quick, deep };
enum class Goal { balanced, generation, first, latency, context, efficiency, responsive, prefill };
struct Options {
    Mode mode = Mode::instant;
    Goal goal = Goal::balanced;
    Count seconds{}; // zero selects the mode default
    Count requests = 1;
    bool force_calibration{};
};
struct Work {
    Count prompt_bytes{}, tokens{};
    Count requests = 1; // including this request
    bool resident{}; // planning only, no loaded-model execution in the CLI
    bool force_calibration{};
    double lookup_ms{};
};
struct Forecast {
    // Nominal milliseconds for ranking. Report broad ranges, never point timings.
    double init{}, load{}, setup{}, prompt{}, interval{}, first{}, total{}, trial{};
    Count inputs{};
};
enum class Loading { copy, mapped, pageable };
constexpr std::string_view name(Loading mode) {
    switch (mode) {
    case Loading::copy: return "copy";
    case Loading::mapped: return "mmap";
    case Loading::pageable: return "pageable";
    }
    return "invalid";
}
// Physical envelope, independent of the copy-based private commit check.
std::optional<MemoryRequest> loading_need(const Plan&, Loading);
bool lock_allowed(Bytes view, Bytes requested, Bytes minimum, Bytes maximum);
struct Settings {
    Count batch = 128, micro = 128;
    bool flash{};
    Bytes affinity{};
    Loading loading = Loading::copy;
    auto operator<=>(const Settings&) const = default;
};

// A required kernel is part of the baseline for its pair, not a tuned override.
inline Settings baseline(const Plan& p) {
    const auto* format = profile(p.key.cache, p.key.technique);
    return {128, 128, format && format->flash};
}

struct Sample {
    // Times include process startup except for the decode interval.
    double first_ms{}, total_ms{}, decode_ms{};
    Count input{}, output{};
    std::string output_hash;
    Bytes ws{}, local{}, shared{}, commit{};
    Count min_limit{}, max_limit{}, peak_temp{}, peak_power{}, min_clock{}, max_clock{};
    int ac_start = -1, ac_end = -1;
    bool historical{};
    double prompt_ms{}, load_ms{}, init_ms{};
};

struct Candidate {
    Plan plan;
    Settings settings;
    double prediction{}; // objective cost
    std::vector<Sample> samples;
    bool failed{};
    Forecast forecast;
    double trial_floor_ms{}; // conservative planning only, never a ranking sample
};
struct Space {
    std::vector<Candidate> candidates;
    std::vector<Rejection> rejected;
    Bytes generated{}, excluded{};
    Count tokens{};
    Goal goal{};
    Work work;
};
Forecast predict(const HardwareProfile&, const Plan&, Work);
void diversify(Space&);
[[nodiscard]] bool backend_fallback(const Candidate& failed, const Candidate& alternate,
                                    const Request& request);
Space generate(const HardwareProfile&, const Model&, const Request&, const Registry&,
               std::span<const Acceleration>, Goal, Work);

enum class Stop { instant, complete, insignificant, deadline, cancelled, failure, conditions, cost, budget, resources };
struct Decision {
    size_t selected{};
    std::optional<size_t> observed;
    Count attempts{}, evaluated{}, reused{};
    Stop stop = Stop::instant;
    double improvement{}, median_cost{}, noise{};
    bool historical{}, current{};
    Count invalid{}, failures{}, retries{};
    double comparison_ms{}, potential_ms{}, saving_ms{};
    double benefit_fraction{};
};
struct Trial {
    std::optional<Sample> sample;
    Stop stop = Stop::complete;
};
// Callback supplies a fresh isolated observation. The deadline is also
// enforced inside that worker's supervisor.
using Measure = std::function<Trial(size_t, double remaining_ms)>;
struct Control {
    std::function<double()> remaining;
    std::function<bool()> cancelled;
    Measure measure;
    std::function<void(const Candidate&, const Sample&)> record;
    std::function<double()> spent;
};
bool needs_new_history(const Space&, Mode, double remaining_ms);
Decision search(Space&, Mode, const Control&);
bool can_revert_moe(const Candidate& chosen, const Candidate& baseline, Count tokens);
bool acceptable(const Candidate&, const Sample&, Count tokens);
double cost(const Candidate&, const Sample&, Goal);
double regret(Goal, double selected, double reference);
std::string_view reason(Stop);
std::string_view objective(Goal);
} // namespace miqos::optimization
