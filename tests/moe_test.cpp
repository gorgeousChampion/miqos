#include "planning_fixture.hpp"
#include "optimizer.hpp"

#include <regex>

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
    const auto single = std::get<gguf::Inspection>(parse(pad(header(1, 1) + arch() +
        tensor("blk.0.ffn_gate.0.weight", 0, {8, 8}, 0)) + std::string(256, 'x')));
    CHECK(single.inventory && single.inventory->blocks.at(0).individual == 256 && !single.experts);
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
    // Valid metadata-only first shard and a split-only continuation.
    const auto whole = planning_fixture::file(true);
    const auto directory_at = whole.find(text("token_embd.weight"));
    const auto entries = static_cast<U32>(packed.tensors.size());
    const auto root = std::string(argv[1]) + "-model-0000";
    const std::vector<std::filesystem::path> group{root + "1-of-00002.gguf", root + "2-of-00002.gguf"};
    write(group[0], header(0, 19) + whole.substr(24, directory_at - 24) + split(0, entries));
    const auto& last = packed.tensors.back();
    const auto final_entry = tensor(last.name, last.type_id, {256, 512, 4}, last.offset);
    const auto directory_end = whole.find(final_entry) + final_entry.size();
    write(group[1], pad(header(entries, 3) + split(1, entries) +
        whole.substr(directory_at, directory_end - directory_at)) + whole.substr(packed.data_offset));
    const auto joined = std::get<gguf::Inspection>(gguf::inspect_shards(group));
    CHECK(joined.weight_bytes == packed.weight_bytes && joined.notes.empty() && !joined.split);
    CHECK(joined.fp16_kv_bytes_per_token == packed.fp16_kv_bytes_per_token);

    using namespace planning;
    auto hw = planning_fixture::machine();
    auto req = planning_fixture::request();
    auto registry = default_registry();
    std::vector<Acceleration> devices{planning_fixture::add_gpu(hw)};
    devices.push_back(devices.front());
    devices.back().target = Target::cuda;
    const auto qwen = std::get<gguf::Inspection>(parse(planning_fixture::file(true, false, true)));
    CHECK(qwen.shared_experts == 1 && qwen.shared_width == 256);
    CHECK(qwen.inventory->blocks.at(1).shared == 3 * 256 * 144 + 1024);
    Model model{"synthetic", qwen, "test"};
    const auto query = [&] { return recommend(hw, {&model, 1}, req, registry, devices); };
    Plan cpu, full, split_plan, partial, host_kv;
    const auto report = recommend(hw, {&model, 1}, req, registry, devices, [&](const Plan& p) {
        const auto& k = p.key;
        if (p.target == Target::cpu) cpu = p;
        if (p.target != Target::cuda) return;
        if (!k.cache_on_device) {
            if (k.gpu_layers == 4 && !k.cpu_expert_layers) host_kv = p;
            return;
        }
        if (k.gpu_layers == 4 && !k.cpu_expert_layers) full = p;
        if (k.gpu_layers == 4 && k.cpu_expert_layers == 4) split_plan = p;
        if (k.gpu_layers == 2 && k.cpu_expert_layers == 3) partial = p;
    });
    CHECK(report.plans.size() == 3 && cpu.routing && full.routing && split_plan.routing && partial.routing);
    CHECK(host_kv.routing && host_kv.routing->transfer_bytes == 1024 + 4 * 4096);
    CHECK(host_kv.routing->crossings == 9 && full.routing->crossings == 1);
    const auto all_routed = 4 * b.packed;
    CHECK(cpu.costs.host_weights == qwen.weight_bytes && cpu.routing->host_routed == all_routed);
    CHECK(full.costs.device_weights - split_plan.costs.device_weights == all_routed);
    CHECK(split_plan.costs.host_weights == qwen.inventory->embedding + all_routed);
    CHECK(split_plan.costs.device_weights + split_plan.costs.host_weights == qwen.weight_bytes);
    CHECK(split_plan.routing->host_active == all_routed / 2 + 144);
    CHECK(cpu.routing->host_active == split_plan.routing->host_active + split_plan.routing->device_active);
    CHECK(cpu.routing->active_elements == qwen.stored_elements - 256 * 255 - 4 * 3 * 512 * 256 * 2);
    CHECK(split_plan.routing->crossings == 9 && split_plan.routing->transfer_bytes == 9 * 1024);
    CHECK(partial.routing->device_routed == b.packed && partial.routing->host_routed == 3 * b.packed);
    const auto spec = static_placement(partial);
    CHECK(spec && spec->cpu_patterns.size() == 1 && spec->n_gpu_layers == 3 && spec->no_host);
    const std::regex pattern(spec->cpu_patterns.front());
    CHECK(std::regex_search("blk.2.ffn_gate_exps.weight", pattern));
    CHECK(!std::regex_search("blk.2.ffn_gate_shexp.weight", pattern));
    CHECK(!std::regex_search("blk.12.ffn_gate_exps.weight", pattern));
    CHECK(static_placement(cpu)->cpu_patterns.empty() && static_placement(full)->cpu_patterns.empty());
    partial.key.build = "unverified";
    CHECK(!static_placement(partial));
    const auto& c = *split_plan.routing;
    CHECK(c.staging == split_plan.allocation.non_local_bytes && c.pageable_weights == c.file_backed_host);
    CHECK(c.copy_commit == split_plan.allocation.host_bytes + split_plan.allocation.local_bytes + c.staging);
    CHECK(c.mapped_commit + c.file_backed_host == c.copy_commit && c.mapped_virtual == qwen.file_bytes);
    const auto forecast = [&](const Plan& p) { return optimization::predict(hw, p, {4096, 12}); };
    CHECK(forecast(split_plan).interval > forecast(full).interval && forecast(full).prompt > 0);
    CHECK(explain(split_plan, req, true).find("Static MoE") != std::string::npos);
    namespace opt = optimization;
    auto auto_request = req;
    auto auto_registry = registry;
    for (auto& engine : auto_registry.backends) engine.tune_batch = true;
    const auto search = [&] {
        return opt::generate(hw, model, auto_request, auto_registry, devices, opt::Goal::generation, {128, 12});
    };
    CHECK(search().candidates.empty());
    auto_request.experimental_moe = true;
    auto space = search();
    CHECK(!space.candidates.empty());
    bool conventional{}, split_found{}, cpu_only{}, expert_only{}, batch_variant{};
    for (const auto& candidate : space.candidates) {
        const auto& p = candidate.plan;
        const auto& k = p.key;
        CHECK(static_placement(p) && p.moe && !p.advanced && !candidate.settings.flash);
        CHECK(p.target == Target::cpu || p.target == Target::cuda);
        cpu_only |= !k.gpu_layers;
        conventional |= k.gpu_layers && k.cpu_expert_layers == k.layers - k.gpu_layers;
        split_found |= k.cpu_expert_layers > k.layers - k.gpu_layers && k.cpu_expert_layers < k.layers;
        expert_only |= k.gpu_layers && k.cpu_expert_layers == k.layers;
        batch_variant |= candidate.settings.micro == 64;
    }
    CHECK(conventional && split_found && cpu_only && expert_only && batch_variant);
    CHECK(space.candidates.front().settings == opt::baseline(space.candidates.front().plan));
    auto_request.priority = Priority::quality;
    CHECK(search().candidates.empty());
    auto_request.priority = Priority::balanced;
    auto_request.validated_only = true;
    CHECK(search().candidates.empty());
    auto_request.validated_only = false;
    auto_request.fixed_cache = Cache::q8_f16;
    CHECK(search().candidates.empty());
    auto_request.fixed_cache.reset();
    auto_request.exact_cpu_expert_blocks = 99;
    CHECK(search().candidates.empty());
    auto_request.exact_cpu_expert_blocks.reset();
    auto_request.limits.gpu.cap_bytes = mib;
    CHECK(!search().candidates.empty() && search().candidates.front().plan.target == Target::cpu);
    auto_request.require_gpu = true;
    CHECK(search().candidates.empty());
    auto_request.require_gpu = false;
    auto_request.commit_limit = 1;
    CHECK(search().candidates.empty());
    auto_request.commit_limit.reset();
    model.info.architecture = "unknown-moe";
    CHECK(search().candidates.empty());
    model.info = qwen;
    req.validated_only = true;
    CHECK(query().plans.empty());
    req.validated_only = false;
    req.commit_limit = 1;
    CHECK(query().plans.empty());
    req.commit_limit.reset();
    req.require_gpu = true;
    req.limits.gpu.cap_bytes = mib;
    CHECK(query().plans.empty());
    req.require_gpu = false;
    CHECK(query().plans.size() == 1);
    req.fixed_cache = Cache::q8_f16;
    const auto compressed = query();
    CHECK(compressed.plans.size() == 1 && compressed.plans.front().advanced);
    CHECK(compressed.plans.front().costs.host_cache < cpu.costs.host_cache);
    req.priority = Priority::quality;
    CHECK(query().plans.empty());
    req.fixed_cache.reset();
    req.priority = Priority::balanced;
    req.limits.ram.cap_bytes = mib;
    CHECK(query().plans.empty());
    req = planning_fixture::request();
    hw.ram.available_bytes = mib;
    CHECK(query().plans.empty());
    hw.ram.available_bytes = 12288 * mib;
    model.info.active_experts = 1;
    const auto fewer = query().plans.front();
    CHECK(fewer.routing->active_elements < c.active_elements);
    CHECK(fewer.costs.host_weights + fewer.costs.device_weights == qwen.weight_bytes);
    model.info.active_experts.reset();
    CHECK(query().plans.empty());
    model.info = qwen;
    model.info.shared_width.reset();
    CHECK(query().plans.empty());
    model.info = qwen;
    model.info.tensors.back().dimensions[1]++;
    CHECK(query().plans.empty());
    model.info = qwen;
    model.info.leading_dense = 1;
    CHECK(query().plans.empty());
    model.info = info;
    CHECK(query().plans.empty());
    model.info = packed;
    model.info.expert_feed_forward.reset();
    CHECK(!query().plans.empty()); // Mixtral-style width
    model.info.experts.reset();
    CHECK(query().plans.empty());
    model.info = planning_fixture::model(true, true).info;
    const auto tied = query().plans.front();
    CHECK(tied.routing->active_elements == packed.stored_elements - 256 * 255 - 4 * 3 * 512 * 256 * 2);
    return 0;
}
