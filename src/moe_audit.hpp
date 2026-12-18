#pragma once

#include "recommend.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <stdexcept>

namespace miqos::execution::moe {
using namespace planning;

enum Role : Count { routed, shared, router, attention, dense, roles };
inline constexpr std::array labels{"routed", "shared", "router", "attention", "dense"};

struct Weight {
    char name[64]{};
    Bytes bytes{};
    Count type{};
};

struct Manifest {
    Count count{}, cpu_prefix{};
    Bytes host{}, device{};
};

struct Evidence {
    Count host[roles]{}, device[roles]{}, verified{}, gpu_blocks{};
    Bytes host_bytes{}, device_bytes{};
    char host_buffer[32]{}, device_buffer[32]{}, problem[64]{};
};

inline Weight weight(const gguf::Tensor& t) {
    Weight w{};
    if (t.name.empty() || t.name.size() >= sizeof(w.name) || !t.bytes)
        throw std::runtime_error("Invalid weight descriptor.");
    std::copy(t.name.begin(), t.name.end(), w.name);
    w.bytes = t.bytes;
    w.type = t.type_id;
    return w;
}

// The manifest comes from the shape-checked, locked single-file inventory.
// Only weight buffers can satisfy an entry. A scheduler copy is insufficient.
class Audit {
    struct Entry {
        const Weight* weight;
        Role role;
        Count block;
        bool gpu;
        const void* observed{};
    };
    std::map<std::string_view, Entry, std::less<>> expected;
    Manifest plan;
    Evidence& result;
    std::array<bool, 256> attention_seen{};
    bool failed{};

    void fail(std::string_view name) {
        if (!failed)
            std::copy_n(name.data(), std::min(name.size(), sizeof(result.problem) - 1), result.problem);
        failed = true;
    }

public:
    Audit(std::span<const Weight> weights, Manifest m, Count layers, Count offload, Evidence& out)
        : plan(m), result(out) {
        const auto first = layers + 1 - offload;
        if (!layers || layers > 256 || offload > layers + 1 || offload == 1 ||
            !m.count || weights.size() != m.count || m.cpu_prefix > layers ||
            (offload ? m.cpu_prefix < first : m.cpu_prefix != layers))
            throw std::runtime_error("Invalid MoE placement bounds.");
        for (const auto& w : weights) {
            const std::string_view name(w.name, std::find(std::begin(w.name), std::end(w.name), '\0'));
            if (name.empty() || name.size() == sizeof(w.name) || !w.bytes)
                throw std::runtime_error("Invalid MoE weight.");
            Role role = dense;
            Count block = layers;
            bool gpu = offload && (name == "output.weight" || name == "output_norm.weight");
            if (name.starts_with("blk.")) {
                const auto last = name.data() + name.size();
                const auto [ptr, ec] = std::from_chars(name.data() + 4, last, block);
                if (ec != std::errc{} || ptr == last || *ptr != '.' || block >= layers)
                    throw std::runtime_error("Invalid MoE block.");
                const std::string_view suffix(ptr + 1, last);
                if (suffix.ends_with("_exps.weight")) role = routed;
                else if (suffix.ends_with("_shexp.weight")) role = shared;
                else if (suffix == "ffn_gate_inp.weight") role = router;
                else if (suffix.starts_with("attn_")) role = attention;
                gpu = block >= (role == routed ? m.cpu_prefix : first);
            }
            if (!expected.emplace(name, Entry{&w, role, block, gpu}).second)
                throw std::runtime_error("Duplicate MoE tensor.");
        }
    }

    void observe(std::string_view name, const void* identity, Count type, Bytes bytes,
                 bool gpu, std::string_view buffer) {
        const auto it = expected.find(name);
        if (it == expected.end()) return fail(name);
        auto& entry = it->second;
        auto& sum = gpu ? result.device_bytes : result.host_bytes;
        const auto cap = gpu ? plan.device : plan.host;
        if (!identity || entry.gpu != gpu || type != entry.weight->type || bytes != entry.weight->bytes ||
            (entry.observed && entry.observed != identity) || buffer.empty() || buffer.size() >= sizeof(result.host_buffer))
            return fail(name);
        if (entry.observed) return;
        if (sum > cap || bytes > cap - sum) return fail(name);
        auto* label = gpu ? result.device_buffer : result.host_buffer;
        if (*label && buffer != label) return fail(name);
        std::copy(buffer.begin(), buffer.end(), label);
        sum += bytes;
        entry.observed = identity;
        ++(gpu ? result.device : result.host)[entry.role];
        if (gpu && entry.role == attention && !attention_seen[entry.block]) {
            attention_seen[entry.block] = true;
            ++result.gpu_blocks;
        }
        ++result.verified;
    }

    bool complete() {
        if (result.verified != plan.count)
            for (const auto& [name, entry] : expected)
                if (!entry.observed) { fail(name); break; }
        return !failed && result.verified == plan.count && result.host_bytes == plan.host &&
               result.device_bytes == plan.device;
    }
};
} // namespace miqos::execution::moe
