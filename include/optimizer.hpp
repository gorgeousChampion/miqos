#pragma once
#include "recommend.hpp"

namespace miqos::optimization {
using namespace planning;

enum class Mode { instant, quick, deep };
enum class Goal { balanced, generation, first, latency, context, efficiency, responsive };
struct Options {
    Mode mode = Mode::instant;
    Goal goal = Goal::balanced;
    Count seconds{}; // zero selects the mode default
};
struct Work { Count prompt_bytes{}, tokens{}; };
struct Settings {
    Count batch = 128, micro = 128;
    bool flash{};
    Bytes affinity{};
    auto operator<=>(const Settings&) const = default;
};

struct Sample {
    // Times include process startup except for the decode interval.
    double first_ms{}, total_ms{}, decode_ms{};
    Count input{}, output{};
    std::string output_hash;
    Bytes ws{}, local{}, shared{}, commit{};
    Count min_limit{}, max_limit{}, peak_temp{}, peak_power{}, min_clock{}, max_clock{};
    int ac_start = -1, ac_end = -1;
    bool historical{};
};

struct Candidate {
    Plan plan;
    Settings settings;
    double prediction{}; // relative cost only
    std::vector<Sample> samples;
    bool failed{};
};
struct Space {
    std::vector<Candidate> candidates;
    std::vector<Rejection> rejected;
    Bytes generated{}, excluded{};
    Count tokens{};
    Goal goal{};
};
Space generate(const HardwareProfile&, const Model&, const Request&, const Registry&,
               std::span<const Acceleration>, Goal, Work);

enum class Stop { instant, complete, insignificant, deadline, cancelled, failure, conditions };
struct Decision {
    size_t selected{};
    std::optional<size_t> observed;
    Count attempts{}, evaluated{}, reused{};
    Stop stop = Stop::instant;
    double improvement{}, median_cost{}, noise{};
    bool historical{}, current{};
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
};
Decision search(Space&, Mode, const Control&);
bool acceptable(const Candidate&, const Sample&, Count tokens);
double cost(const Candidate&, const Sample&, Goal);
double regret(Goal, double selected, double reference);
std::string_view reason(Stop);
std::string_view objective(Goal);
} // namespace miqos::optimization
