#include "planning_fixture.hpp"

#include <fstream>
#include <iostream>

using namespace miqos;
using namespace fixture;
#define CHECK(condition) do { if (!(condition)) { std::cerr << __LINE__ << ": " #condition "\n"; return 1; } } while (false)

namespace {
gguf::Result parse(const std::string& data) {
    std::istringstream stream(data);
    return gguf::inspect(stream);
}

std::string split(U32 index, U32 count = 2) {
    return field("split.no", 2, integer(index, 2)) + field("split.count", 2, integer(2, 2)) +
        field("split.tensors.count", 5, u32(count));
}

void write(const std::filesystem::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << data;
    out.close();
}
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const auto packed = planning_fixture::model(true).info;
    CHECK(packed.inventory && packed.inventory->blocks.size() == 4);
    const auto& b = packed.inventory->blocks.at(0);
    CHECK(b.packed == 3 * 512 * 4 * 144 && b.router == 4096 && b.shared == 0);
    CHECK(b.attention < packed.inventory->blocks.at(3).attention);
    const auto mixed = pad(header(4, 7) + arch("deepseek2") +
        field("deepseek2.expert_shared_count", 4, u32(2)) +
        field("deepseek2.expert_count", 4, u32(8)) +
        field("deepseek2.expert_used_count", 4, u32(3)) +
        field("deepseek2.leading_dense_block_count", 4, u32(1)) +
        field("deepseek2.attention.kv_lora_rank", 4, u32(512)) +
        field("deepseek2.expert_group_count", 4, u32(4)) +
        tensor("blk.0.ffn_up.weight", 0, {8, 8}, 0) +
        tensor("blk.1.ffn_up_exp.7.weight", 0, {8, 8}, 256) +
        tensor("blk.1.ffn_gate_shexp.weight", 0, {8, 16}, 512) +
        tensor("blk.1.ffn_gate_inp.weight", 0, {8, 8}, 1024)) + std::string(1280, 'x');
    const auto info = std::get<gguf::Inspection>(parse(mixed));
    CHECK(info.leading_dense == 1 && info.shared_experts == 2 && info.expert_groups == 4);
    CHECK(info.experts == 8 && info.active_experts == 3 && info.kv_lora_rank == 512);
    CHECK(!info.fp16_kv_bytes_per_token && info.inventory->blocks.at(0).dense == 256);
    const auto& block = info.inventory->blocks.at(1);
    CHECK(block.shared == 512 && block.individual == 256 && block.router == 256);
    auto bad = mixed;
    bad[bad.find("7.weight")] = '8';
    CHECK(std::holds_alternative<gguf::Error>(parse(bad)));
    const auto prefix = header(1, 2) + arch() + field("llama.expert_count", 4, u32(4));
    const auto name = "blk.0.ffn_down_exps.weight";
    CHECK(std::holds_alternative<gguf::Error>(parse(pad(prefix + tensor(name, 0, {8, 8, 3}, 0)) +
        std::string(768, 'x'))));
    CHECK(std::holds_alternative<gguf::Error>(parse(prefix + tensor(name, 0, {1ULL << 61, 8, 4}, 0))));

    const std::string base = std::string(argv[1]) + "-moe-0000";
    const std::vector<std::filesystem::path> paths{base + "1-of-00002.gguf", base + "2-of-00002.gguf"};
    const auto first = pad(header(1, 5) + arch() + field("llama.expert_count", 4, u32(4)) + split(0) +
        tensor(name, 0, {8, 8, 4}, 0)) + std::string(1024, 'x');
    write(paths[0], first);
    CHECK(std::holds_alternative<gguf::Error>(gguf::inspect_shards({paths[0]})));
    CHECK(std::holds_alternative<gguf::Error>(gguf::inspect_shards({paths[0], paths[0]})));
    const auto second = [&](std::string metadata, std::string extra = {}, std::string label = "blk.0.ffn_up_exps.weight") {
        write(paths[1], pad(header(1, extra.empty() ? 3 : 4) + metadata + extra +
            tensor(label, 0, {8, 8, 4}, 0)) + std::string(1024, 'x'));
        return gguf::inspect_shards(paths);
    };
    CHECK(std::holds_alternative<gguf::Error>(second(split(0))));
    CHECK(std::holds_alternative<gguf::Error>(second(split(1, 3))));
    CHECK(std::holds_alternative<gguf::Error>(second(split(1), {}, name)));
    CHECK(std::holds_alternative<gguf::Error>(second(split(1), arch("other"))));
    CHECK(std::holds_alternative<gguf::Error>(second(split(1), field("llama.expert_count", 4, u32(5)))));
    const auto combined = std::get<gguf::Inspection>(second(split(1)));
    CHECK(combined.shard_data_offsets.size() == 2 && combined.tensors.back().shard == 1);
    CHECK(combined.inventory->blocks.at(0).packed == 2048 && combined.weight_bytes == 2048);
    CHECK(combined.file_bytes == combined.data_offset + combined.weight_bytes && combined.stored_elements == 512);
    return 0;
}
