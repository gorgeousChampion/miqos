#include "gguf.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace miqos::gguf {

std::optional<std::uint64_t> Inspection::fp16_kv_bytes(std::uint64_t tokens) const {
    if (!tokens || !fp16_kv_bytes_per_token || !attention.context || tokens > *attention.context ||
        *fp16_kv_bytes_per_token > std::numeric_limits<std::uint64_t>::max() / tokens) {
        return std::nullopt;
    }
    return *fp16_kv_bytes_per_token * tokens;
}

std::string_view file_type_name(std::uint32_t type) {
    // general.file_type describes a conversion recipe, not a GGML tensor type.
    static constexpr std::string_view names[]{
        "F32","F16","Q4_0","Q4_1","","","","Q8_0","Q5_0","Q5_1",
        "Q2_K","Q3_K_S","Q3_K_M","Q3_K_L","Q4_K_S","Q4_K_M","Q5_K_S","Q5_K_M",
        "Q6_K","IQ2_XXS","IQ2_XS","Q2_K_S","IQ3_XS","IQ3_XXS","IQ1_S","IQ4_NL",
        "IQ3_S","IQ3_M","IQ2_S","IQ2_M","IQ4_XS","IQ1_M","BF16","","","",
        "TQ1_0","TQ2_0","MXFP4_MOE","NVFP4","Q1_0","Q2_0","F8_E4M3"
    };
    return type < std::size(names) ? names[type] : std::string_view{};
}

namespace {
using U64 = std::uint64_t;
using U32 = std::uint32_t;
using Number = std::optional<U64>;
constexpr U64 max_directory = 128ULL << 20;
constexpr U64 max_keys = 65536;
constexpr U64 max_tensors = 100000;
constexpr U64 max_array_items = 4ULL << 20;

[[noreturn]] void invalid(std::string message) {
    throw Error{ErrorKind::malformed, std::move(message)};
}
[[noreturn]] void unsupported(std::string message) {
    throw Error{ErrorKind::unsupported, std::move(message)};
}
[[noreturn]] void limit(std::string message) {
    throw Error{ErrorKind::limit, std::move(message)};
}

U64 add(U64 a, U64 b) {
    if (b > std::numeric_limits<U64>::max() - a) invalid("Integer addition overflow");
    return a + b;
}

U64 product(U64 a, U64 b) {
    if (a && b > std::numeric_limits<U64>::max() / a) invalid("Integer product overflow");
    return a * b;
}

U64 aligned(U64 offset, U32 alignment) {
    return add(offset, (alignment - offset % alignment) % alignment);
}

struct Encoding {
    U32 id;
    std::string_view name;
    U32 block, bytes;
};

// GGML row block layouts. IDs and sizes follow llama.cpp gguf-py constants.
constexpr Encoding encodings[]{
    {0,"F32",1,4}, {1,"F16",1,2}, {2,"Q4_0",32,18}, {3,"Q4_1",32,20},
    {6,"Q5_0",32,22}, {7,"Q5_1",32,24}, {8,"Q8_0",32,34}, {9,"Q8_1",32,36},
    {10,"Q2_K",256,84}, {11,"Q3_K",256,110}, {12,"Q4_K",256,144},
    {13,"Q5_K",256,176}, {14,"Q6_K",256,210}, {15,"Q8_K",256,292},
    {16,"IQ2_XXS",256,66}, {17,"IQ2_XS",256,74}, {18,"IQ3_XXS",256,98},
    {19,"IQ1_S",256,50}, {20,"IQ4_NL",32,18}, {21,"IQ3_S",256,110},
    {22,"IQ2_S",256,82}, {23,"IQ4_XS",256,136}, {24,"I8",1,1},
    {25,"I16",1,2}, {26,"I32",1,4}, {27,"I64",1,8}, {28,"F64",1,8},
    {29,"IQ1_M",256,56}, {30,"BF16",1,2}, {34,"TQ1_0",256,54},
    {35,"TQ2_0",256,66}, {39,"MXFP4",32,17}, {40,"NVFP4",64,36},
    {41,"Q1_0",128,18}, {42,"Q2_0",64,18}, {43,"F8_E4M3",1,1}
};

class Reader {
    std::istream& input;
    U64 length;
    U64 cursor = 0;

    void check(U64 n) const {
        if (n > length - cursor) invalid("Truncated GGUF directory");
        if (n > max_directory - cursor) limit("Directory exceeds 128 MiB");
    }

public:
    explicit Reader(std::istream& stream) : input(stream) {
        input.seekg(0, std::ios::end);
        const std::streamoff end = input.tellg();
        if (end < 0 || !input.seekg(0)) throw Error{ErrorKind::io, "Cannot determine file length"};
        length = static_cast<U64>(end);
    }

    U64 size() const { return length; }
    U64 position() const { return cursor; }

    void read(char* data, U64 n) {
        check(n);
        if (!input.read(data, static_cast<std::streamsize>(n))) {
            throw Error{ErrorKind::io, "GGUF read failed"};
        }
        cursor += n;
    }

    template<class T> T number() {
        static_assert(std::endian::native == std::endian::little);
        T value{};
        read(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }

    void skip(U64 n) {
        check(n);
        if (n <= 1024) {
            char scratch[1024];
            read(scratch, n);
        } else {
            cursor += n;
            if (!input.seekg(static_cast<std::streamoff>(cursor))) {
                throw Error{ErrorKind::io, "GGUF seek failed"};
            }
        }
    }

    std::string name(U64 maximum) {
        const auto n = number<U64>();
        if (n == 0 || n > maximum) invalid("Invalid identifier length");
        check(n);
        std::string value(static_cast<std::size_t>(n), '\0');
        read(value.data(), n);
        if (std::any_of(value.begin(), value.end(), [](unsigned char c) { return c < 33 || c > 126; })) {
            unsupported("Non-printable or non-ASCII identifier");
        }
        return value;
    }

    // Optional labels never control paths or commands. Discard unsafe or
    // oversized values without rejecting an otherwise inspectable directory.
    std::string label() {
        const auto n = number<U64>();
        if (n > 256) {
            skip(n);
            return {};
        }
        std::string value(static_cast<std::size_t>(n), '\0');
        read(value.data(), n);
        for (unsigned char c : value) if (c < 32 || c > 126) return {};
        return value;
    }
};

enum class Type : U32 {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};

Type read_type(Reader& r) {
    const auto code = r.number<U32>();
    if (code > static_cast<U32>(Type::f64)) unsupported("Metadata type " + std::to_string(code));
    return static_cast<Type>(code);
}

void skip_values(Reader& r, Type type, U64 count) {
    static constexpr U32 widths[]{1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type == Type::array) unsupported("Nested metadata arrays");
    if (type == Type::string) {
        for (U64 i = 0; i < count; ++i) r.skip(r.number<U64>());
    } else if (type == Type::boolean) {
        for (U64 i = 0; i < count; ++i) {
            if (r.number<std::uint8_t>() > 1) invalid("Invalid boolean");
        }
    } else {
        r.skip(product(count, widths[static_cast<U32>(type)]));
    }
}

struct Field {
    Type type;
    U64 value = 0, begin = 0, length = 0;
};
using Fields = std::map<std::string, Field, std::less<>>;

Fields metadata(Reader& r, Inspection& info) {
    Fields fields;
    U64 items = 0, key_bytes = 0;
    for (U64 i = 0; i < info.metadata_count; ++i) {
        auto key = r.name(65535);
        key_bytes += key.size();
        if (key_bytes > (4ULL << 20)) limit("Too many metadata key bytes");
        const auto type = read_type(r);
        auto [it, inserted] = fields.emplace(std::move(key), Field{type});
        if (!inserted) invalid("Duplicate metadata key");
        it->second.begin = r.position();
        auto& value = it->second.value;
        if (it->first == "general.architecture") {
            if (type != Type::string) invalid("Architecture must be a string");
            info.architecture = r.name(128);
        } else if (it->first == "general.type") {
            if (type != Type::string) invalid("Artifact type must be a string");
            info.artifact_type = r.name(128);
        } else if (type == Type::string && it->first == "general.name") {
            info.name = r.label();
        } else if (type == Type::string && it->first == "general.license") {
            info.license = r.label();
        } else if (type == Type::string && it->first == "general.finetune") {
            info.finetune = r.label();
        } else if (type == Type::string && it->first == "tokenizer.ggml.model") {
            info.tokenizer = r.label();
        } else if (type == Type::array) {
            const auto item_type = read_type(r);
            const auto count = r.number<U64>();
            if (count > max_array_items - items) limit("Too many metadata array elements");
            if (item_type == Type::string && it->first == "tokenizer.ggml.tokens") info.vocabulary = count;
            items += count;
            skip_values(r, item_type, count);
        } else if (type == Type::u32 || type == Type::i32) {
            value = r.number<U32>();
        } else if (type == Type::u16) {
            value = r.number<std::uint16_t>();
        } else if (type == Type::u64) {
            value = r.number<U64>();
        } else {
            skip_values(r, type, 1);
        }
        it->second.length = r.position() - it->second.begin;
    }
    return fields;
}

Number field(const Fields& fields, std::string_view key, Type expected) {
    const auto it = fields.find(key);
    if (it == fields.end()) return std::nullopt;
    if (it->second.type != expected) invalid("Wrong type for " + std::string(key));
    return it->second.value;
}

void decode_metadata(Inspection& info, const Fields& fields, U64 tensors) {
    info.alignment = static_cast<U32>(field(fields, "general.alignment", Type::u32).value_or(32));
    if (info.alignment < 8 || info.alignment % 8) invalid("Invalid alignment");
    if (!std::has_single_bit(info.alignment)) unsupported("Non-power-of-two alignment");
    if (auto v = field(fields, "general.file_type", Type::u32)) {
        info.file_type = static_cast<U32>(*v);
    }
    if (auto v = field(fields, "general.quantization_version", Type::u32)) {
        info.quantization_version = static_cast<U32>(*v);
    }
    if (info.file_type && file_type_name(*info.file_type).empty()) {
        info.notes.emplace_back("Unsupported declared quantization recipe");
    }
    const auto parts = field(fields, "split.count", Type::u16);
    const auto index = field(fields, "split.no", Type::u16);
    const auto total = field(fields, "split.tensors.count", Type::i32);
    if (parts || index || total) {
        if (!parts || !index || *index >= *parts ||
            (total && (*total > 0x7fffffff || *total < tensors || (*parts == 1 && *total != tensors)))) {
            invalid("Inconsistent split metadata");
        }
        info.split = Split{static_cast<std::uint16_t>(*index),
                           static_cast<std::uint16_t>(*parts), total};
        if (*parts > 1) info.notes.emplace_back("Shard only. Whole-model totals are unknown");
    }
    if (info.architecture.empty()) {
        if (!index || *index == 0) invalid("Missing general.architecture");
        info.notes.emplace_back("Architecture unavailable on continuation shard");
        return;
    }
    const auto& arch = info.architecture;
    bool compatible = arch == "llama" || arch == "qwen2" || arch == "qwen3" ||
                      arch == "qwen2moe" || arch == "qwen3moe" || arch == "olmoe";
    if (!compatible) info.notes.emplace_back("Unsupported architecture for KV estimates");
    if (info.artifact_type && *info.artifact_type != "model") {
        compatible = false;
        info.notes.emplace_back("Unsupported artifact type for KV estimates");
    }
    if (fields.contains(arch + ".attention.sliding_window") ||
        fields.contains(arch + ".attention.sliding_window_pattern")) {
        compatible = false;
        info.notes.emplace_back("Sliding-window KV estimation unsupported");
    }
    for (const auto* suffix : {".attention.kv_lora_rank", ".attention.key_length_mla",
                               ".attention.value_length_mla", ".ssm.state_size", ".attention.shared_kv_layers"}) {
        if (fields.contains(arch + suffix)) {
            compatible = false;
            info.notes.emplace_back("Nonstandard cache geometry is unsupported");
        }
    }
    auto number = [&](const char* suffix, bool allow_zero = false) -> Number {
        const auto key = arch + suffix;
        const auto it = fields.find(key);
        if (it == fields.end()) return std::nullopt;
        const auto type = it->second.type;
        const auto value = it->second.value;
        if (type == Type::array) {
            compatible = false;
            info.notes.push_back("Unsupported per-layer metadata " + key);
            return std::nullopt;
        }
        if (type != Type::u32 && type != Type::u64) invalid("Wrong type for " + key);
        if (!value && !allow_zero) {
            compatible = false;
            info.notes.push_back("Zero dimension in " + key);
        }
        return value;
    };
    info.attention = {number(".context_length"), number(".block_count"),
                      number(".embedding_length"), number(".attention.head_count"),
                      number(".attention.head_count_kv"), number(".attention.key_length"),
                      number(".attention.value_length")};
    info.experts = number(".expert_count");
    info.active_experts = number(".expert_used_count");
    info.feed_forward = number(".feed_forward_length");
    info.expert_feed_forward = number(".expert_feed_forward_length");
    info.shared_experts = number(".expert_shared_count", true);
    info.shared_width = number(".expert_shared_feed_forward_length", true);
    info.leading_dense = number(".leading_dense_block_count", true);
    info.expert_groups = number(".expert_group_count", true);
    info.groups_used = number(".expert_group_used_count", true);
    info.kv_lora_rank = number(".attention.kv_lora_rank");
    info.sliding_window = number(".attention.sliding_window");
    if (!compatible || (info.split && info.split->count > 1) || !tensors) return;
    const auto& a = info.attention;
    if (!a.layers || !a.heads || !a.embedding) {
        info.notes.emplace_back("Incomplete attention metadata");
        return;
    }
    const auto heads = a.kv_heads.value_or(*a.heads);
    if (*a.heads % heads || ((!a.key_length || !a.value_length) && *a.embedding % *a.heads)) {
        info.notes.emplace_back("Inconsistent attention dimensions");
        return;
    }
    const auto width = *a.embedding / *a.heads;
    const auto pair = add(a.key_length.value_or(width), a.value_length.value_or(width));
    info.fp16_kv_bytes_per_token = product(product(*a.layers, heads), product(pair, 2));
}

void read_tensors(Reader& r, Inspection& info, U64 count) {
    std::set<std::string, std::less<>> names;
    bool quantized = false;
    U64 end = 0;
    for (U64 i = 0; i < count; ++i) {
        Tensor tensor;
        if (info.split) tensor.shard = info.split->index;
        tensor.name = r.name(64);
        if (!names.insert(tensor.name).second) invalid("Duplicate tensor name");
        tensor.rank = r.number<U32>();
        if (tensor.rank == 0 || tensor.rank > 4) invalid("Invalid tensor rank");
        tensor.elements = 1;
        for (U32 axis = 0; axis < tensor.rank; ++axis) {
            const auto size = r.number<U64>();
            if (!size || size > 0x7fffffffffffffffULL) invalid("Invalid tensor dimension");
            tensor.dimensions[axis] = size;
            tensor.elements = product(tensor.elements, size);
        }
        tensor.type_id = r.number<U32>();
        const auto encoding = std::find_if(std::begin(encodings), std::end(encodings),
            [&](const Encoding& entry) { return entry.id == tensor.type_id; });
        if (encoding == std::end(encodings)) {
            unsupported("GGML tensor type " + std::to_string(tensor.type_id));
        }
        if (tensor.dimensions[0] % encoding->block) invalid("Partial quantization block in row");
        quantized |= encoding->block > 1;
        tensor.encoding = encoding->name;
        tensor.bytes = product(tensor.elements / encoding->block, encoding->bytes);
        tensor.offset = r.number<U64>();
        if (tensor.offset % info.alignment || tensor.offset < end) {
            invalid("Unaligned or overlapping tensor offset");
        }
        if (tensor.offset != aligned(end, info.alignment)) {
            unsupported("Non-contiguous tensor directory");
        }
        end = add(tensor.offset, tensor.bytes);
        info.stored_elements = add(info.stored_elements, tensor.elements);
        info.weight_bytes = add(info.weight_bytes, tensor.bytes);
        info.tensors.push_back(std::move(tensor));
    }
    info.data_offset = count ? aligned(r.position(), info.alignment) : r.position();
    if (info.data_offset > r.size() || end > r.size() - info.data_offset) {
        invalid("Tensor range exceeds file length");
    }
    if (!count) info.notes.emplace_back("No tensor payload");
    if (quantized && !info.quantization_version) {
        info.notes.emplace_back("Missing quantization version");
    }
    if (info.quantization_version && *info.quantization_version != 2) {
        info.notes.emplace_back("Unverified quantization version. Sizes assume standard GGML blocks");
    }
}

// Classification uses names only. Planning separately requires exact dimensions
// and a complete architecture-specific set of projections.
void inventory(Inspection& info) {
    if (!info.experts && !info.active_experts && !info.shared_experts && !info.shared_width &&
        !info.expert_feed_forward &&
        !info.architecture.ends_with("moe") &&
        std::none_of(info.tensors.begin(), info.tensors.end(), [](const auto& t) {
            for (std::string_view stem : {".ffn_down.", ".ffn_gate.", ".ffn_up."}) {
                const auto pos = t.name.find(stem);
                if (pos == t.name.npos || pos + stem.size() >= t.name.size()) continue;
                const char first = t.name[pos + stem.size()];
                if (first >= '0' && first <= '9') return true;
            }
            return t.name.find("_exp") != t.name.npos || t.name.find("shexp") != t.name.npos ||
                   t.name.find("ffn_gate_inp") != t.name.npos;
        })) return;
    if (!info.experts || !info.active_experts)
        info.notes.emplace_back("Incomplete routing metadata. Expert selection is unknown");
    else if (*info.active_experts > *info.experts)
        info.notes.emplace_back("Experts per token exceeds expert count");
    auto& totals = info.inventory.emplace();
    for (const auto& t : info.tensors) {
        const auto charge = [&](U64& value) { value = add(value, t.bytes); };
        std::string_view n = t.name;
        if (n == "token_embd.weight") charge(totals.embedding);
        else if (n == "output.weight" || n == "output_norm.weight") charge(totals.output);
        else if (!n.starts_with("blk.")) charge(totals.other);
        else {
            n.remove_prefix(4);
            U32 index{};
            const auto [end, ec] = std::from_chars(n.data(), n.data() + n.size(), index);
            if (ec != std::errc{} || end == n.data() + n.size() || *end != '.' ||
                (info.attention.layers && index >= *info.attention.layers))
                invalid("Invalid MoE block index");
            n.remove_prefix(end - n.data() + 1);
            auto& block = totals.blocks[index];
            if (n.starts_with("attn_")) charge(block.attention);
            else if (n.starts_with("ffn_gate_inp.") || n == "exp_probs_b" || n.starts_with("exp_probs_b."))
                charge(block.router);
            else if (n.starts_with("ffn_") && n.find("_shexp.") != n.npos) charge(block.shared);
            else if (n.starts_with("ffn_") && n.ends_with("_exps.weight")) {
                if (t.rank != 3 || (info.experts && *info.experts != t.dimensions[2]))
                    invalid("Inconsistent packed expert axis");
                charge(block.packed);
            } else if (n.starts_with("ffn_") && n.ends_with(".weight")) {
                n.remove_suffix(7);
                const auto dot = n.find('.');
                const auto base = n.substr(0, dot);
                if (dot != n.npos && (base == "ffn_gate" || base == "ffn_down" || base == "ffn_up" ||
                    base == "ffn_gate_exp" || base == "ffn_down_exp" || base == "ffn_up_exp")) {
                    U32 expert{};
                    const auto last = n.data() + n.size();
                    const auto id = std::from_chars(n.data() + dot + 1, last, expert);
                    if (id.ec != std::errc{} || id.ptr != last || t.rank != 2 ||
                        (info.experts && expert >= *info.experts)) invalid("Invalid individual expert");
                    charge(block.individual);
                } else if (n == "ffn_down" || n == "ffn_gate" || n == "ffn_up" || n == "ffn_norm")
                    charge(block.dense);
                else charge(block.other);
            } else charge(block.other);
        }
    }
}

Inspection directory(std::istream& input, Fields& fields) {
    Reader reader(input);
    Inspection info;
    info.file_bytes = reader.size();
    if (reader.number<U32>() != 0x46554747) invalid("Missing GGUF magic");
    info.version = reader.number<U32>();
    if (info.version != 2 && info.version != 3) {
        unsupported("Expected little-endian GGUF version 2 or 3");
    }
    const auto count = reader.number<U64>();
    info.metadata_count = reader.number<U64>();
    if (count > max_tensors || info.metadata_count > max_keys) limit("Too many directory entries");
    fields = metadata(reader, info);
    decode_metadata(info, fields, count);
    read_tensors(reader, info, count);
    return info;
}

bool identical(std::istream& a, const Field& x, std::istream& b, const Field& y) {
    if (x.type != y.type || x.length != y.length) return false;
    if (!a.seekg(x.begin) || !b.seekg(y.begin)) throw Error{ErrorKind::io, "Metadata seek failed"};
    std::array<char, 4096> left, right;
    for (U64 remaining = x.length; remaining;) {
        const auto n = std::min<U64>(remaining, left.size());
        if (!a.read(left.data(), n) || !b.read(right.data(), n))
            throw Error{ErrorKind::io, "Metadata comparison failed"};
        if (!std::equal(left.begin(), left.begin() + n, right.begin())) return false;
        remaining -= n;
    }
    return true;
}

std::ifstream open_file(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error))
        throw Error{ErrorKind::io, "Expected a readable regular file"};
    std::ifstream input(path, std::ios::binary);
    if (!input) throw Error{ErrorKind::io, "Cannot open GGUF file"};
    return input;
}

template<class Read>
Result guarded(Read read) {
    try {
        auto info = read();
        inventory(info);
        return info;
    } catch (const Error& error) {
        return error;
    } catch (const std::ios_base::failure&) {
        return Error{ErrorKind::io, "GGUF stream error"};
    } catch (const std::bad_alloc&) {
        return Error{ErrorKind::limit, "Insufficient memory for directory"};
    }
}

} // namespace

Result inspect(std::istream& input) {
    return guarded([&] { Fields fields; return directory(input, fields); });
}

Result inspect(const std::filesystem::path& path) {
    return guarded([&] {
        auto input = open_file(path);
        Fields fields;
        return directory(input, fields);
    });
}

Result inspect_shards(const std::vector<std::filesystem::path>& paths) {
    return guarded([&] {
        if (paths.size() < 2 || paths.size() > 32) limit("Expected 2-32 ordered shards");
        const auto digits = [](std::size_t n) { return std::to_wstring(100000 + n).substr(1); };
        const auto ending = L"-00001-of-" + digits(paths.size()) + L".gguf";
        auto stem = paths.front().filename().wstring();
        if (!stem.ends_with(ending) || stem.size() == ending.size()) invalid("Invalid first shard name");
        stem.resize(stem.size() - ending.size());
        auto first = open_file(paths.front());
        Fields fields;
        auto info = directory(first, fields);
        if (!info.split || info.split->index || info.split->count != paths.size() ||
            !info.split->total_tensors || !*info.split->total_tensors)
            invalid("Missing shards or inconsistent split header");
        const auto expected = *info.split->total_tensors;
        if (expected > max_tensors) limit("Too many tensors across shards");
        info.shard_data_offsets.push_back(info.data_offset);
        std::set<std::string> names;
        for (const auto& t : info.tensors) names.insert(t.name);
        for (std::size_t i = 1; i < paths.size(); ++i) {
            if (paths[i] != paths.front().parent_path() /
                (stem + L"-" + digits(i + 1) + ending.substr(6))) invalid("Unexpected shard name or order");
            auto stream = open_file(paths[i]);
            Fields repeated;
            auto part = directory(stream, repeated);
            if (!part.split || part.split->index != i || part.split->count != paths.size() ||
                part.split->total_tensors != expected || part.version != info.version ||
                part.alignment != info.alignment || part.tensors.empty() ||
                part.tensors.size() + info.tensors.size() > expected)
                invalid("Incompatible shard header");
            info.data_offset = add(info.data_offset, part.data_offset);
            if (info.data_offset > max_directory) limit("Combined directory exceeds 128 MiB");
            for (const auto& [key, value] : repeated) {
                if (key == "split.no") continue;
                const auto it = fields.find(key);
                if (it == fields.end() || !identical(first, it->second, stream, value))
                    invalid("Inconsistent metadata across shards");
            }
            info.shard_data_offsets.push_back(part.data_offset);
            info.file_bytes = add(info.file_bytes, part.file_bytes);
            info.stored_elements = add(info.stored_elements, part.stored_elements);
            info.weight_bytes = add(info.weight_bytes, part.weight_bytes);
            for (auto& t : part.tensors) {
                if (!names.insert(t.name).second) invalid("Duplicate tensor across shards");
                info.tensors.push_back(std::move(t));
            }
        }
        if (info.tensors.size() != expected) invalid("Incomplete tensor set");
        for (auto key : {"split.no", "split.count", "split.tensors.count"}) fields.erase(key);
        info.split.reset();
        info.notes.clear();
        info.metadata_count = fields.size();
        decode_metadata(info, fields, expected);
        if (!info.quantization_version && std::any_of(info.tensors.begin(), info.tensors.end(),
                [](const auto& t) { return t.encoding.starts_with("Q") || t.encoding.starts_with("IQ"); }))
            info.notes.emplace_back("Missing quantization version");
        if (info.quantization_version && *info.quantization_version != 2)
            info.notes.emplace_back("Unverified quantization version");
        return info;
    });
}

} // namespace miqos::gguf
