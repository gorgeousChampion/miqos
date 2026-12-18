#pragma once

#include "gguf_fixture.hpp"
#include "recommend.hpp"

#include <sstream>
#include <stdexcept>

namespace planning_fixture {
using namespace miqos;
using namespace miqos::planning;

inline HardwareProfile machine() {
    HardwareProfile h;
    h.cpu.architecture = CpuArchitecture::x86_64;
    h.cpu.physical_cores = 8;
    h.cpu.logical_processors = 16;
    h.cpu.features.avx2 = h.cpu.features.fma = true;
    h.ram = {16384 * mib, 12288 * mib, 25};
    h.gpu.discovery_complete = true;
    h.gpu.query_process_id = 7;
    return h;
}

inline Acceleration add_gpu(HardwareProfile& h, Count vendor = 0x10de, bool integrated = false) {
    GpuInfo g;
    g.adapter_luid = 100 + h.gpu.adapters.size();
    g.vendor_id = vendor;
    g.model = "synthetic " + std::to_string(g.adapter_luid);
    g.kind = integrated ? GpuKind::integrated : GpuKind::discrete;
    g.physical_adapter_count = 1;
    if (!integrated) {
        g.dedicated_video_bytes = 8192 * mib;
        g.memory.non_local = ProcessSegment{8192 * mib, 0};
        g.memory.dedicated = AdapterUsage{0, 0};
    }
    g.memory.local = ProcessSegment{8192 * mib, 0};
    g.shared_system_bytes = 8192 * mib;
    g.memory.shared = AdapterUsage{0, 0};
    h.gpu.adapters.push_back(g);
    return {g.adapter_luid, vendor, Target::vulkan, Support::experimental, "synthetic compute", {}};
}

inline Request request() {
    Request r;
    r.limits.ram.cap_bytes = 8192 * mib;
    r.limits.gpu.cap_bytes = 8192 * mib;
    r.machine_revision = "test machine and driver";
    r.workload_revision = "test prompt and response";
    return r;
}

// Exercise the actual reader. Payload contents have no inference meaning.
inline std::string file(bool moe = false, bool tied = false, bool shared = false) {
    using namespace fixture;
    const std::string architecture = shared ? "qwen2moe" : "llama";
    auto metadata = arch(architecture) + field("general.name", 8, text("Example Instruct")) +
        field("general.license", 8, text("mit")) + field("general.file_type", 4, u32(15)) +
        field("general.quantization_version", 4, u32(2)) +
        field("tokenizer.ggml.model", 8, text("llama")) +
        field("tokenizer.ggml.tokens", 9, u32(8) + u64(256));
    for (int i = 0; i < 256; ++i) metadata += text(std::to_string(i));
    metadata += field(architecture + ".context_length", 4, u32(8192)) +
        field(architecture + ".embedding_length", 4, u32(256)) + field(architecture + ".block_count", 4, u32(4)) +
        field(architecture + ".attention.head_count", 4, u32(2)) + field(architecture + ".attention.head_count_kv", 4, u32(2)) +
        field(architecture + ".feed_forward_length", 4, u32(512));
    if (moe) metadata += field(architecture + ".expert_count", 4, u32(4)) +
        field(architecture + ".expert_used_count", 4, u32(2)) + field(architecture + ".expert_feed_forward_length", 4, u32(512));
    if (shared) {
        metadata += field(architecture + ".expert_shared_count", 4, u32(1)) +
            field(architecture + ".expert_shared_feed_forward_length", 4, u32(256));
    }
    std::string directory;
    U64 count = 0, payload = 0;
    const auto add = [&](std::string name, std::initializer_list<U64> dims, U32 type = 12) {
        ++count;
        directory += tensor(name, type, dims, payload);
        U64 elements = 1;
        for (auto dim : dims) elements *= dim;
        payload += type == 0 ? elements * 4 : elements / 256 * (type == 12 ? 144 : 210);
    };
    add("token_embd.weight", {256, 256});
    add("output_norm.weight", {256}, 0);
    if (!tied) add("output.weight", {256, 256});
    for (int i = 0; i < 4; ++i) {
        const auto b = "blk." + std::to_string(i) + ".";
        for (auto name : {"attn_q", "attn_k", "attn_v", "attn_output"})
            add(b + name + ".weight", {256, 256}, i == 3 ? 14 : 12);
        add(b + "attn_norm.weight", {256}, 0);
        add(b + "ffn_norm.weight", {256}, 0);
        if (shared) {
            for (const auto n : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "ffn_gate_inp_shexp.weight"})
                add(b + n, {256}, 0);
            for (const auto n : {"ffn_down_shexp.weight", "ffn_up_shexp.weight", "ffn_gate_shexp.weight"})
                add(b + n, {256, 256});
        }
        if (moe) {
            add(b + "ffn_gate_inp.weight", {256, 4}, 0);
            add(b + "ffn_down_exps.weight", {512, 256, 4});
            add(b + "ffn_gate_exps.weight", {256, 512, 4});
            add(b + "ffn_up_exps.weight", {256, 512, 4});
        } else {
            add(b + "ffn_down.weight", {512, 256});
            add(b + "ffn_gate.weight", {256, 512});
            add(b + "ffn_up.weight", {256, 512});
        }
    }
    return pad(header(count, shared ? 18 : moe ? 16 : 13) + metadata + directory) + std::string(payload, '\0');
}

inline Model model(bool moe = false, bool tied = false) {
    std::istringstream in(file(moe, tied));
    auto parsed = gguf::inspect(in);
    if (auto* error = std::get_if<gguf::Error>(&parsed)) throw std::runtime_error(error->message);
    return {"test", std::get<gguf::Inspection>(std::move(parsed)), "v1", 0};
}
} // namespace planning_fixture
