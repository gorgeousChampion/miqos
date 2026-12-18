#include "placement.hpp"

#include <algorithm>
#include <charconv>
#include <limits>

namespace miqos::planning {
namespace {
Bytes add(Bytes a, Bytes b) {
    if (b > std::numeric_limits<Bytes>::max() - a) throw detail::Overflow{};
    return a + b;
}
Bytes mul(Bytes a, Bytes b) {
    if (a && b > std::numeric_limits<Bytes>::max() / a) throw detail::Overflow{};
    return a * b;
}
Bytes padded(Bytes bytes, Bytes unit) {
    return add(bytes, (unit - bytes % unit) % unit);
}
} // namespace

std::optional<CacheStorage> cache_storage(DenseCache d, Cache id) {
    const auto* p = profile(id);
    if (!p || !d.context || !d.sequences || !d.layers || d.device_layers > d.layers ||
        !d.heads || !d.kv_heads || d.heads % d.kv_heads || !d.key_width || !d.value_width ||
        d.key_width % p->key.elements || d.value_width % p->value.elements ||
        (p->flash && d.key_width != d.value_width)) return {};
    try {
        const auto cells = mul(padded(d.context, 256), d.sequences);
        if (cells > std::numeric_limits<Count>::max()) return {};
        const auto tensor = [&](Row row, Bytes width) {
            const auto bytes = mul(width / row.elements, row.bytes);
            // Padding cells already aligns every dense tensor to 256 bytes.
            return mul(mul(bytes, d.kv_heads), cells);
        };
        const auto k = tensor(p->key, d.key_width);
        const auto v = tensor(p->value, d.value_width);
        const auto payload = add(k, v);
        const auto square = [](Bytes n) { return mul(4, mul(n, n)); };
        Bytes rotation = 0, tables = 0;
        if (p->key.elements > 1 && d.key_width % 64 == 0)
            rotation = square(d.key_width & (~d.key_width + 1)); // largest dividing power of two
        if (p->value.elements > 1 && d.value_width % 64 == 0)
            rotation = add(rotation, square(64));
        if (rotation) {
            for (Bytes n = 64; n <= std::max(d.key_width, d.value_width); n = mul(n, 2))
                tables = add(tables, square(n));
        }
        const auto host = d.layers - d.device_layers;
        // Check the complete storage even if each pool fits individually.
        (void)add(mul(add(payload, rotation), d.layers), tables);
        return CacheStorage{cells, mul(k, d.layers), mul(v, d.layers), mul(payload, host),
                       mul(payload, d.device_layers), mul(rotation, host),
                       mul(rotation, d.device_layers), tables};
    } catch (const detail::Overflow&) {
        return {};
    }
}

std::optional<MemoryRequest> Footprint::allocation(std::optional<Bytes> luid) const {
    try {
        return MemoryRequest{
            add(add(host_weights, host_cache), add(host_engine, host_buffers)),
            add(add(device_weights, device_cache), add(device_engine, device_buffers)), non_local, luid};
    } catch (const detail::Overflow&) {
        return std::nullopt;
    }
}

std::vector<std::string> expert_patterns(Count first, Count end) {
    std::vector<std::string> patterns;
    if (end > 256) return patterns;
    for (Count i = first; i < end; ++i)
        patterns.push_back("^blk\\." + std::to_string(i) +
            R"(\.ffn_(up|down|gate)_exps\.weight$)");
    return patterns;
}

std::optional<StaticPlacement> static_placement(const Plan& p) {
    const auto& k = p.key;
    if (!p.moe || !p.routing || k.build != "b13361" || p.target == Target::external ||
        !k.layers || k.layers > 256 || k.gpu_layers > k.layers ||
        (p.target == Target::cpu) != (k.gpu_layers == 0) ||
        bool(k.luid) != bool(k.gpu_layers) || k.output_on_device != bool(k.luid) ||
        (k.cache_on_device && !k.luid) || k.cpu_expert_layers > k.layers ||
        k.cpu_expert_layers < k.layers - k.gpu_layers) return {};
    StaticPlacement spec{k.gpu_layers + Count(k.output_on_device), k.cache_on_device,
                         p.target == Target::cuda, {}};
    // Only the overlap with GPU blocks needs a CPU override. Keep router
    // and shared branch on the block's device.
    spec.cpu_patterns = expert_patterns(k.layers - k.gpu_layers, k.cpu_expert_layers);
    return spec;
}

namespace detail {
namespace {
std::string task_evidence(const gguf::Inspection& m, Task task) {
    std::string label = m.name + " " + m.finetune;
    for (auto& c : label) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 'a' - 'A');
    const auto has = [&](std::string_view word) {
        const auto letter = [](char c) { return c >= 'a' && c <= 'z'; };
        for (auto pos = label.find(word); pos != std::string::npos; pos = label.find(word, pos + 1)) {
            const auto end = pos + word.size();
            if ((!pos || !letter(label[pos - 1])) && (end == label.size() || !letter(label[end]))) return true;
        }
        return false;
    };
    const bool instruct = has("instruct") || has("chat");
    const bool math = has("math");
    const bool code = has("code") || has("coder");
    if (!m.name.empty() && instruct && math && task == Task::math)
        return "The model labels identify a math instruction model.";
    if (!m.name.empty() && instruct && code && task == Task::code)
        return "The model labels identify a coding instruction model.";
    if (!m.name.empty() && instruct && !math && !code && (task == Task::chat || task == Task::summary))
        return task == Task::chat ? "The model declares chat or instruction tuning." :
            "Instruction tuning is a provisional match for summarization.";
    throw Missing{"No matching task evidence in the model name or fine-tuning labels."};
}

Count precision(std::string_view type) {
    if (type == "F32") return 32;
    if (type == "F16" || type == "BF16") return 16;
    if (type.size() >= 4 && type[0] == 'Q' && type[1] >= '2' && type[1] <= '8') {
        return static_cast<Count>(type[1] - '0');
    }
    throw Missing{"Unsupported weight precision.", Support::unsupported};
}
} // namespace

Layout analyze(const Model& model, const Request& request) {
    const auto& m = model.info;
    Layout l;
    if (m.split && m.split->count > 1) throw Missing{"A single shard cannot establish whole-model costs."};
    const bool olmoe = m.architecture == "olmoe";
    if (!olmoe && m.architecture != "llama" && m.architecture != "qwen2" &&
        m.architecture != "qwen3" && m.architecture != "qwen3moe" && m.architecture != "qwen2moe")
        throw Missing{"No placement model for this architecture.", Support::unsupported};
    if (m.artifact_type && *m.artifact_type != "model") {
        throw Missing{"This artifact is not a standalone model.", Support::unsupported};
    }
    if (request.task == Task::completion && model.revision == stories_digest && !model.download_bytes) {
        l.suitability = "Explicit local Stories test fixture matched by SHA-256. No license label in the file.";
    } else {
        if (m.license != "apache-2.0" && m.license != "mit" && m.license != "Apache-2.0" && m.license != "MIT")
            throw Missing{"The declared license is missing or needs review."};
        l.suitability = task_evidence(m, request.task);
    }
    if (m.tokenizer.empty() || !m.vocabulary || !*m.vocabulary)
        throw Missing{"Missing tokenizer or vocabulary metadata."};
    if (!m.file_type || gguf::file_type_name(*m.file_type).empty() || m.tensors.empty() ||
        !m.weight_bytes || !m.stored_elements || !m.notes.empty()) {
        throw Missing{"Incomplete or unsupported model layout. Run inspect for details."};
    }
    const auto& a = m.attention;
    if (!a.context || !a.embedding || !a.layers || !a.heads || !m.feed_forward ||
        !*a.embedding || !*a.layers || !*a.heads || !*m.feed_forward || !m.fp16_kv_bytes_per_token ||
        *a.layers > 256 || *a.embedding > 65536 || *a.heads > 1024 || *m.feed_forward > 1048576) {
        throw Missing{"Attention, layer or feed-forward metadata is missing or outside planning limits."};
    }
    if (request.context > *a.context) throw Missing{"The required context exceeds the model's declared limit.", Support::unsupported};
    l.layers = static_cast<Count>(*a.layers);
    l.width = *a.embedding;
    l.heads = *a.heads;
    l.kv_heads = a.kv_heads.value_or(l.heads);
    l.key_width = a.key_length.value_or(l.width / l.heads);
    l.value_width = a.value_length.value_or(l.width / l.heads);
    if (!l.kv_heads || l.heads % l.kv_heads || !l.key_width || !l.value_width ||
        l.key_width > 1024 || l.value_width > 1024) throw Missing{"Unsupported attention geometry."};
    l.moe = m.experts.has_value();
    const bool shared = m.architecture == "qwen2moe";
    if (olmoe && (!l.moe || l.kv_heads != l.heads || l.key_width * l.heads != l.width ||
                  l.value_width != l.key_width))
        throw Missing{"Unsupported OLMoE attention geometry."};
    if ((!l.moe && (m.inventory || m.expert_feed_forward || m.shared_width)) ||
        m.leading_dense.value_or(0) || m.expert_groups.value_or(0) || m.groups_used.value_or(0) ||
        (shared && (!m.shared_width.value_or(0) || *m.shared_width > 1048576 ||
                    m.shared_experts.value_or(1) != 1)) ||
        (!shared && (m.shared_experts.value_or(0) || m.shared_width.value_or(0))) ||
        (l.moe && !shared && !olmoe && m.architecture != "llama" && m.architecture != "qwen3moe"))
        throw Missing{"Unsupported expert layout.", Support::unsupported};
    l.active = m.active_experts.value_or(1);
    if (l.moe != m.active_experts.has_value() || (m.architecture.ends_with("moe") && !l.moe) ||
        (l.moe && (!l.active || l.active > *m.experts || *m.experts > 1024))) {
        throw Missing{"Expert count and active expert count must both be known and consistent."};
    }
    l.ffn = *m.feed_forward;
    // Mixtral uses the Llama FFN width. Require all projections to agree.
    const auto expert_width = m.expert_feed_forward.value_or(olmoe || m.architecture == "llama" ? l.ffn : 0);
    if (l.moe) {
        if (!expert_width || expert_width > 1048576 ||
            ((olmoe || m.architecture == "llama") && expert_width != l.ffn)) throw Missing{"Inconsistent expert width."};
        l.ffn = add(std::max(l.ffn, m.shared_width.value_or(0)), mul(expert_width, l.active));
        l.block_elements.resize(l.layers + 1);
        l.expert_elements.resize(l.layers + 1);
    }
    l.prefix.resize(l.layers + 1);
    l.expert_prefix.resize(l.layers + 1);
    std::vector<unsigned> seen(l.layers);
    unsigned required = 511;
    if (l.moe) required |= 512;
    if (shared) required |= 32768 | 65536 | 131072 | 262144;
    if (m.architecture == "qwen2" || shared) required |= 1024 | 2048 | 4096;
    if (olmoe || m.architecture.starts_with("qwen3")) required |= 8192 | 16384;
    Bytes total = 0;
    l.bits = 32;
    for (const auto& t : m.tensors) {
        if (!t.bytes) throw Missing{"Tensor size unavailable."};
        total = add(total, t.bytes);
        l.largest = std::max(l.largest, t.bytes);
        l.bits = std::min(l.bits, precision(t.encoding));
        std::string_view name = t.name;
        const auto shape = [&](Bytes x, Bytes y = 0, Bytes z = 0) {
            if (t.rank != (z ? 3u : y ? 2u : 1u) || t.dimensions[0] != x ||
                t.dimensions[1] != y || t.dimensions[2] != z)
                throw Missing{"Tensor dimensions disagree with the declared architecture."};
        };
        if (name == "token_embd.weight") {
            shape(l.width, *m.vocabulary);
            l.embedding = t.bytes;
            l.vocab = t.dimensions[1];
        } else if (name == "output.weight" || name == "output_norm.weight") {
            l.output = add(l.output, t.bytes);
            l.output_elements = add(l.output_elements, t.elements);
            if (name == "output.weight") {
                shape(l.width, *m.vocabulary);
                l.output_present = true;
            } else {
                shape(l.width);
                l.output_norm = true;
            }
        } else if (name.starts_with("blk.")) {
            name.remove_prefix(4);
            const auto dot = name.find('.');
            if (dot == name.npos) throw Missing{"Invalid block identifier."};
            Count index{};
            const auto parsed = std::from_chars(name.data(), name.data() + dot, index);
            if (parsed.ec != std::errc{} || parsed.ptr != name.data() + dot || index >= l.layers ||
                (dot > 1 && name.front() == '0'))
                throw Missing{"Layer index disagrees with the model directory."};
            name.remove_prefix(dot + 1);
            l.prefix[index + 1] = add(l.prefix[index + 1], t.bytes);
            if (l.moe) l.block_elements[index + 1] = add(l.block_elements[index + 1], t.elements);
            const auto mark = [&](unsigned flag, Bytes x, Bytes y = 0, Bytes z = 0) {
                shape(x, y, z);
                if (!(required & flag) || (seen[index] & flag)) throw Missing{"Unexpected block tensor."};
                seen[index] |= flag;
            };
            const auto experts = m.experts.value_or(0);
            const auto ff = l.moe ? expert_width : l.ffn;
            const auto sw = m.shared_width.value_or(0);
            if (name == "attn_q.weight") mark(1, l.width, l.key_width * l.heads);
            else if (name == "attn_k.weight") mark(2, l.width, l.key_width * l.kv_heads);
            else if (name == "attn_v.weight") mark(4, l.width, l.value_width * l.kv_heads);
            else if (name == "attn_output.weight") mark(8, l.value_width * l.heads, l.width);
            else if (name == "attn_norm.weight") mark(16, l.width);
            else if (name == "ffn_norm.weight") mark(32, l.width);
            else if (name == (l.moe ? "ffn_down_exps.weight" : "ffn_down.weight")) mark(64, ff, l.width, experts);
            else if (name == (l.moe ? "ffn_gate_exps.weight" : "ffn_gate.weight")) mark(128, l.width, ff, experts);
            else if (name == (l.moe ? "ffn_up_exps.weight" : "ffn_up.weight")) mark(256, l.width, ff, experts);
            else if (name == "ffn_gate_inp.weight") mark(512, l.width, experts);
            else if (name == "attn_q.bias") mark(1024, l.key_width * l.heads);
            else if (name == "attn_k.bias") mark(2048, l.key_width * l.kv_heads);
            else if (name == "attn_v.bias") mark(4096, l.value_width * l.kv_heads);
            else if (name == "attn_q_norm.weight") mark(8192, olmoe ? l.width : l.key_width);
            else if (name == "attn_k_norm.weight") mark(16384, olmoe ? l.width : l.key_width);
            else if (name == "ffn_gate_inp_shexp.weight") mark(32768, l.width);
            else if (name == "ffn_gate_shexp.weight") mark(65536, l.width, sw);
            else if (name == "ffn_up_shexp.weight") mark(131072, l.width, sw);
            else if (name == "ffn_down_shexp.weight") mark(262144, sw, l.width);
            else throw Missing{"Unmodeled block tensor.", Support::unsupported};
            if (name.ends_with("_exps.weight")) {
                if (!experts || t.bytes % experts || t.elements % experts)
                    throw Missing{"Uneven packed expert slices."};
                l.expert_elements[index + 1] = add(l.expert_elements[index + 1], t.elements);
                l.expert_prefix[index + 1] = add(l.expert_prefix[index + 1], t.bytes);
            }
        } else throw Missing{"Unmodeled global tensor.", Support::unsupported};
    }
    if (!l.embedding || !l.output_norm || total != m.weight_bytes ||
        std::any_of(seen.begin(), seen.end(), [required](unsigned mask) { return mask != required; })) {
        throw Missing{"Incomplete or unsupported transformer tensor set."};
    }
    if (l.bits < request.min_weight_bits) throw Missing{"Weight precision falls below your minimum.", Support::unsupported};
    if (l.bits < 16 && m.quantization_version != 2u) throw Missing{"Unknown quantization version."};
    for (Count i = 1; i <= l.layers; ++i) {
        if (l.moe) {
            l.block_elements[i] = add(l.block_elements[i], l.block_elements[i - 1]);
            l.expert_elements[i] = add(l.expert_elements[i], l.expert_elements[i - 1]);
        }
        l.prefix[i] = add(l.prefix[i], l.prefix[i - 1]);
        l.expert_prefix[i] = add(l.expert_prefix[i], l.expert_prefix[i - 1]);
    }
    return l;
}

MoeCost routing_cost(const gguf::Inspection& m, const Layout& l, const Plan& p) {
    const auto& k = p.key;
    const auto& c = p.costs;
    const Count first = l.layers - k.gpu_layers;
    const Count boundary = k.cpu_expert_layers;
    MoeCost cost;
    cost.experts = *m.experts;
    cost.selected = l.active;
    cost.attention_ops_per_position = mul(mul(2, l.heads), add(l.key_width, l.value_width));
    cost.host_routed = l.expert_prefix[boundary];
    cost.device_routed = l.expert_prefix.back() - cost.host_routed;
    const auto active = [&](Bytes n) { return mul(n / cost.experts, cost.selected); };
    // Embedding lookup reads one row. A tied classifier still reads the full table.
    const auto split = [&](const auto& all, const auto& routed, Bytes row, Bytes output) {
        const auto dense = all[first] - routed[first];
        const auto host = add(add(dense, row), active(routed[boundary]));
        const auto device = add(all.back() - routed.back() - dense, active(routed.back() - routed[boundary]));
        if (!l.output_present) output = add(output, mul(row, l.vocab));
        return std::pair{add(host, k.output_on_device ? 0 : output),
                         add(device, k.output_on_device ? output : 0)};
    };
    const auto bytes = split(l.prefix, l.expert_prefix, l.embedding / l.vocab, l.output);
    const auto elements = split(l.block_elements, l.expert_elements, l.width, l.output_elements);
    cost.host_active = bytes.first;
    cost.device_active = bytes.second;
    cost.host_elements = elements.first;
    cost.device_elements = elements.second;
    cost.active_elements = add(elements.first, elements.second);
    // One hidden vector at the host/GPU boundary and a round trip per
    // split FFN. Host KV may additionally move Q/K/V and attention output.
    // Excludes route indices, logits and device-specific copies.
    cost.crossings = Count(k.gpu_layers != 0) + 2 * (boundary - first);
    cost.transfer_bytes = mul(mul(4, l.width), cost.crossings);
    if (!k.cache_on_device && k.gpu_layers) {
        const auto qkvo = mul(add(l.heads, l.kv_heads), add(l.key_width, l.value_width));
        cost.transfer_bytes = add(cost.transfer_bytes, mul(mul(4, qkvo), k.gpu_layers));
        cost.crossings += 2 * k.gpu_layers;
    }
    cost.mapped_virtual = m.file_bytes;
    cost.pageable_weights = cost.file_backed_host = c.host_weights;
    cost.staging = k.luid ? c.non_local : 0;
    const auto allocation = c.allocation(k.luid);
    if (!allocation) throw Overflow{};
    cost.copy_commit = add(add(allocation->host_bytes, allocation->local_bytes), allocation->non_local_bytes);
    cost.mapped_commit = cost.copy_commit - cost.file_backed_host;
    return cost;
}

Footprint estimate(const gguf::Inspection& m, const Layout& l, const Backend& engine,
                   const Technique& technique, const Key& key, const GpuInfo* gpu) {
    Footprint costs;
    const auto first = l.layers - key.gpu_layers;
    Bytes moved = l.prefix.back() - l.prefix[first];
    if (key.cpu_expert_layers > first) moved -= l.expert_prefix[key.cpu_expert_layers] - l.expert_prefix[first];
    if (key.output_on_device) moved = add(moved, l.output);
    // Keep input embeddings resident on the host. A tied output may need a GPU copy.
    costs.host_weights = m.weight_bytes - moved;
    costs.device_weights = key.output_on_device && !l.output_present ? add(moved, l.embedding) : moved;
    const auto storage = cache_storage({l.layers, l.heads, l.kv_heads, l.key_width, l.value_width,
        key.context, key.sequences, key.cache_on_device ? key.gpu_layers : 0}, technique.pair);
    if (!storage) throw Missing{"Incompatible cache geometry or cache storage overflow."};
    const auto tokens = storage->cells;
    costs.device_cache = storage->device;
    costs.host_cache = storage->host;
    costs.host_rotation = storage->host_rotation;
    costs.device_rotation = storage->device_rotation;
    costs.rotation_tables = storage->tables;

    // Planning envelope for one microbatch of at most 128 tokens. Include
    // attention scores even for fused paths, logits, a staging tensor and
    // residual/FFN scratch. Runtime allocations still need calibration.
    const auto batch = std::min<Bytes>(tokens, 128);
    const auto scores = mul(mul(batch, tokens), l.heads);
    const auto activations = mul(batch, add(mul(8, l.width), mul(3, l.ffn)));
    const auto scratch = mul(4, add(scores, activations));
    const auto logits = mul(4, mul(l.vocab, key.sequences));
    costs.host_buffers = add(add(l.largest, logits), add(64 * mib, key.threads * 4ULL * mib));
    if (first || !key.output_on_device || !key.cache_on_device || key.cpu_expert_layers)
        costs.host_buffers = add(costs.host_buffers, scratch);
    costs.host_buffers = add(costs.host_buffers, add(costs.host_rotation, costs.rotation_tables));
    costs.host_engine = add(*engine.host_overhead, mul(m.data_offset, 3));
    if (gpu) {
        costs.device_engine = *engine.device_overhead;
        costs.device_buffers = add(add(scratch, 128 * mib), costs.device_rotation);
        // b13361 still uses CUDA_Host for output and compute transfers
        // with no_host. Budget the full scratch envelope plus alignment.
        auto staging = *engine.shared_staging;
        if (engine.target == Target::cuda) {
            staging = add(staging, padded(add(scratch, logits), 16 * mib));
            costs.device_buffers = add(costs.device_buffers, padded(costs.device_weights / 32, mib));
        }
        if (gpu->kind == GpuKind::integrated) {
            costs.device_buffers = add(costs.device_buffers, staging);
        } else {
            costs.non_local = staging;
        }
    }
    return costs;
}
} // namespace detail
} // namespace miqos::planning
