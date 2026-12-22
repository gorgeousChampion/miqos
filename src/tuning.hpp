#pragma once
#include "session.hpp"

namespace miqos::execution {
namespace opt = optimization;
using Prepare = std::function<Launch(const HardwareProfile&, const Plan&, const Request&, opt::Loading)>;
using Cancel = std::function<bool()>;

struct LookupTimes {
    double model{}, executable{}, decrypt{}, parse{}, files{}, evaluate{};
};

struct History {
    std::filesystem::path directory;
    std::string identity;
    std::string_view status = "unavailable";
    std::filesystem::path store;
    std::string route, configuration, binding;
    std::vector<std::string> names;
    bool recalibrate{};
    mutable LookupTimes time{};
    bool focus(opt::Space&, const HardwareProfile&, const std::string&) const;
    void restore(opt::Space&, const HardwareProfile&, const ResourcePolicy&, const Cancel&, bool details) const;
    bool save(const opt::Candidate&, const opt::Sample&, const HardwareProfile&) const;
};

enum class Evidence { strict, forecast, telemetry, thermal, power, invalid };
Evidence classify(const opt::Candidate&, const opt::Sample&, Count tokens, const HardwareProfile&,
                  Count start_limit, Count start_temp);
std::string operating_identity(const HardwareProfile&);
History open_history(const Options&, const HardwareProfile&, const Request&, const Model&, HANDLE, const Cancel&, bool);
int optimize(const HardwareProfile&, const Request&, const Options&, const Model&, HANDLE,
             const Registry&, std::span<const Acceleration>, const Prepare&, const Cancel&, std::stop_token);
} // namespace miqos::execution
