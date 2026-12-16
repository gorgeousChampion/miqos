#pragma once

#include "recommend.hpp"

namespace miqos::planning::detail {

struct Missing { std::string reason; Support status = Support::unknown; };
struct Overflow {};
struct Layout {
    Count layers{}, bits{};
    Bytes embedding{}, output{}, largest{}, vocab{}, width{}, ffn{};
    Bytes key_width{}, value_width{}, kv_heads{}, heads{}, active{};
    // prefix[i] holds the byte count for blocks [0,i).
    std::vector<Bytes> prefix, expert_prefix;
    bool moe{}, output_present{}, output_norm{};
    std::string suitability;
};

[[nodiscard]] Layout analyze(const gguf::Inspection&, const Request&);
[[nodiscard]] Footprint estimate(const gguf::Inspection&, const Layout&, const Backend&,
                                 const Technique&, const Key&, const GpuInfo*);

} // namespace miqos::planning::detail
