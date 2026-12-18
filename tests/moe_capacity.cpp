#include "planning_fixture.hpp"

#include <iostream>

namespace {
using namespace fixture;

// Synthetic seekable directory. No backing store for the declared payload.
// A payload read fails even when a valid extent was reported.
class Directory : public std::stringbuf {
    U64 length;
    bool at_end{};
public:
    Directory(const Bytes& bytes, U64 payload) : std::stringbuf(bytes), length(bytes.size() + payload) {}
    pos_type seekpos(pos_type pos, std::ios::openmode mode) override {
        at_end = false;
        return std::stringbuf::seekpos(pos, mode);
    }
    pos_type seekoff(off_type off, std::ios::seekdir dir, std::ios::openmode mode) override {
        if (dir == std::ios::end && off == 0) at_end = true;
        if (at_end && off == 0 && (dir == std::ios::end || dir == std::ios::cur))
            return pos_type(static_cast<off_type>(length));
        at_end = false;
        return std::stringbuf::seekoff(off, dir, mode);
    }
};

miqos::gguf::Inspection synthetic(bool shared, U32 type) {
    const std::string family = shared ? "qwen2moe" : "qwen3moe";
    const U32 layers = shared ? 24 : 48, heads = shared ? 16 : 32, kv = shared ? 16 : 4;
    const U32 experts = shared ? 60 : 128, width = shared ? 1408 : 768;
    const U32 vocab = 151936;
    // Fictional test artifact. No license or tensor recipe inferred for any public file.
    auto meta = arch(family) + field("general.name", 8, text("Synthetic Instruct")) +
        field("general.license", 8, text("mit")) + field("general.quantization_version", 4, u32(2)) +
        field("general.file_type", 4, u32(shared ? 12 : type == 10 ? 10 : 15)) +
        field("tokenizer.ggml.model", 8, text("gpt2")) +
        field("tokenizer.ggml.tokens", 9, u32(8) + u64(vocab)) + Bytes(vocab * 8, '\0');
    const auto number = [&](std::string key, U32 n) { meta += field(family + "." + key, 4, u32(n)); };
    number("block_count", layers);
    number("embedding_length", 2048);
    number("attention.head_count", heads);
    number("attention.head_count_kv", kv);
    number("attention.key_length", 128);
    number("attention.value_length", 128);
    number("feed_forward_length", shared ? 5632 : 6144);
    number("context_length", shared ? 32768 : 262144);
    number("expert_count", experts);
    number("expert_used_count", shared ? 4 : 8);
    number("expert_feed_forward_length", width);
    if (shared) number("expert_shared_feed_forward_length", 5632);
    U64 payload = 0, count = 0;
    Bytes tensors;
    const auto add = [&](std::string name, std::initializer_list<U64> dims, U32 enc = 13) {
        tensors += tensor(name, enc, dims, payload);
        ++count;
        U64 size = 1;
        for (auto d : dims) size *= d;
        payload += enc == 0 ? size * 4 : enc == 2 ? size / 32 * 18 :
            size / 256 * (enc == 10 ? 84 : enc == 11 ? 110 : enc == 12 ? 144 : 176);
    };
    add("token_embd.weight", {2048, vocab});
    add("output.weight", {2048, vocab});
    add("output_norm.weight", {2048}, 0);
    for (U32 i = 0; i < layers; ++i) {
        const auto b = "blk." + std::to_string(i) + ".";
        add(b + "attn_norm.weight", {2048}, 0);
        add(b + "attn_q.weight", {2048, heads * 128});
        add(b + "attn_k.weight", {2048, kv * 128});
        add(b + "attn_v.weight", {2048, kv * 128});
        add(b + "attn_output.weight", {heads * 128, 2048});
        add(b + "ffn_norm.weight", {2048}, 0);
        add(b + "ffn_gate_inp.weight", {2048, experts}, 0);
        add(b + "ffn_up_exps.weight", {2048, width, experts}, type);
        add(b + "ffn_gate_exps.weight", {2048, width, experts}, type);
        add(b + "ffn_down_exps.weight", {width, 2048, experts}, shared ? 2 : type);
        if (shared) {
            for (auto n : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "ffn_gate_inp_shexp.weight"})
                add(b + n, {2048}, 0);
            add(b + "ffn_gate_shexp.weight", {2048, 5632});
            add(b + "ffn_up_shexp.weight", {2048, 5632});
            add(b + "ffn_down_shexp.weight", {5632, 2048});
        } else {
            add(b + "attn_q_norm.weight", {128}, 0);
            add(b + "attn_k_norm.weight", {128}, 0);
        }
    }
    Directory dir(pad(header(count, shared ? 19 : 18) + meta + tensors), payload);
    std::istream input(&dir);
    auto result = miqos::gguf::inspect(input);
    if (auto* error = std::get_if<miqos::gguf::Error>(&result)) throw std::runtime_error(error->message);
    return std::get<miqos::gguf::Inspection>(std::move(result));
}
} // namespace

int main() {
    using namespace miqos;
    using namespace planning;
    auto hw = planning_fixture::machine();
    hw.cpu.physical_cores = 24;
    hw.cpu.logical_processors = 32;
    auto proof = planning_fixture::add_gpu(hw);
    proof.target = Target::cuda;
    hw.gpu.adapters.front().memory.local->budget_bytes = 7188 * mib;
    auto r = planning_fixture::request();
    r.require_gpu = true;
    r.limits.gpu.cap_bytes = 6676 * mib;
    for (U32 type : {11, 10, 12}) {
        Model m{"synthetic", synthetic(type == 11, type)};
        std::cout << m.info.architecture << " GGML " << type << " stored " << m.info.stored_elements
                  << " bytes " << m.info.weight_bytes << '\n';
        for (U32 cap : {4429, 8192, 12288}) {
            r.limits.ram.cap_bytes = U64(cap) * mib;
            hw.ram.available_bytes = U64(cap + 1024) * mib;
            for (U32 context : {4096, 8192, 16384}) {
                r.context = context;
                const auto report = recommend(hw, {&m, 1}, r, default_registry(), {&proof, 1});
                std::cout << cap << " MiB " << context;
                const bool expected = type == 11 ? cap > 4429 || context <= 8192 :
                                      type == 10 && cap >= 8192;
                if (expected == report.plans.empty()) return 1;
                if (report.plans.empty()) {
                    std::cout << " excluded\n";
                    continue;
                }
                const auto& p = report.plans.front();
                const auto& a = p.allocation;
                if (!p.routing || !p.key.cpu_expert_layers || p.costs.host_weights + p.costs.device_weights !=
                    m.info.weight_bytes || a.host_bytes + a.non_local_bytes > U64(cap) * mib ||
                    a.local_bytes + a.non_local_bytes > r.limits.gpu.cap_bytes || type == 12) return 1;
                std::cout << " GPU blocks " << p.key.gpu_layers << " CPU expert blocks " << p.key.cpu_expert_layers
                          << " device KV " << p.key.cache_on_device << " host/local/shared MiB "
                          << (a.host_bytes + mib - 1) / mib << "/" << (a.local_bytes + mib - 1) / mib
                          << "/" << (a.non_local_bytes + mib - 1) / mib
                          << " commit MiB " << (p.routing->copy_commit + mib - 1) / mib
                          << " active " << p.routing->active_elements << '\n';
            }
        }
    }
}
