#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace miqos::gguf {

enum class ErrorKind { io, malformed, unsupported, limit };

struct Error {
    ErrorKind kind;
    std::string message;
};

struct Tensor {
    std::string name;
    std::array<std::uint64_t, 4> dimensions{};
    std::uint32_t rank{};
    std::uint32_t type_id{};
    std::string_view encoding; // static name
    std::uint64_t offset{};    // relative to this shard data start
    std::uint64_t elements{};
    std::uint64_t bytes{};
    std::uint16_t shard{};
};

struct BlockStorage {
    std::uint64_t packed{}, individual{}, shared{}, router{}, attention{}, dense{}, other{};
};

struct Inventory {
    std::map<std::uint32_t, BlockStorage> blocks;
    std::uint64_t embedding{}, output{}, other{};
};

struct Split {
    std::uint16_t index; // zero-based
    std::uint16_t count;
    std::optional<std::uint64_t> total_tensors;
};

struct Attention {
    std::optional<std::uint64_t> context, layers, embedding, heads, kv_heads;
    std::optional<std::uint64_t> key_length, value_length;
};

struct Inspection {
    std::uint32_t version{};
    std::uint64_t file_bytes{}, metadata_count{}, data_offset{};
    std::uint32_t alignment = 32;
    std::string architecture;
    std::string name, finetune, license, tokenizer;
    std::optional<std::uint64_t> vocabulary;
    std::optional<std::uint64_t> experts, active_experts, feed_forward, expert_feed_forward;
    std::optional<std::uint64_t> shared_experts, shared_width, leading_dense, expert_groups, groups_used;
    std::optional<std::uint64_t> kv_lora_rank, sliding_window;
    std::optional<Inventory> inventory;
    std::vector<std::uint64_t> shard_data_offsets; // populated only for complete sets
    std::optional<std::string> artifact_type;
    std::optional<std::uint32_t> file_type, quantization_version;
    std::optional<Split> split;
    Attention attention;
    std::vector<Tensor> tensors;
    // Exact totals for stored tensors in this file, excluding padding.
    std::uint64_t stored_elements{}, weight_bytes{};
    // Single-sequence, dense attention approximation. No runtime buffers.
    std::optional<std::uint64_t> fp16_kv_bytes_per_token;
    [[nodiscard]] std::optional<std::uint64_t> fp16_kv_bytes(std::uint64_t tokens) const;
    std::vector<std::string> notes;
};

using Result = std::variant<Inspection, Error>;

// Requires a seekable binary stream. Never requests tensor payloads.
[[nodiscard]] Result inspect(std::istream& input);
[[nodiscard]] Result inspect(const std::filesystem::path& path);
[[nodiscard]] Result inspect_shards(const std::vector<std::filesystem::path>& paths);
[[nodiscard]] std::string_view file_type_name(std::uint32_t type);

} // namespace miqos::gguf
