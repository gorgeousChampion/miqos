#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace fixture {
using Bytes = std::string;
using U64 = std::uint64_t;
using U32 = std::uint32_t;

inline Bytes integer(U64 value, unsigned width) {
    Bytes bytes;
    for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<char>(value & 255));
        value >>= 8;
    }
    return bytes;
}
inline Bytes u32(U32 value) { return integer(value, 4); }
inline Bytes u64(U64 value) { return integer(value, 8); }
inline Bytes text(std::string_view value) { return u64(value.size()) + Bytes(value); }
inline Bytes header(U64 tensors, U64 fields, U32 version = 3) {
    return "GGUF" + u32(version) + u64(tensors) + u64(fields);
}
inline Bytes field(std::string_view name, U32 type, const Bytes& value) {
    return text(name) + u32(type) + value;
}
inline Bytes arch(std::string_view name = "llama") {
    return field("general.architecture", 8, text(name));
}
inline Bytes tensor(std::string_view name, U32 type, std::initializer_list<U64> shape, U64 offset) {
    Bytes data = text(name) + u32(static_cast<U32>(shape.size()));
    for (auto length : shape) data += u64(length);
    return data + u32(type) + u64(offset);
}
inline Bytes pad(Bytes data, unsigned alignment = 32) {
    data.append((alignment - data.size() % alignment) % alignment, '\0');
    return data;
}
inline Bytes mixed() {
    return pad(header(2, 11) +
        field("llama.context_length", 4, u32(8192)) +
        field("llama.block_count", 4, u32(32)) +
        field("llama.embedding_length", 4, u32(4096)) +
        field("llama.attention.head_count", 4, u32(32)) +
        field("llama.attention.head_count_kv", 10, u64(8)) +
        field("general.file_type", 4, u32(15)) +
        field("general.quantization_version", 4, u32(2)) +
        field("tokenizer.ggml.tokens", 9, u32(8) + u64(2) + text("a") + text("b")) +
        field("tokenizer.ggml.scores", 9, u32(6) + u64(2) + u64(0)) +
        field("general.alignment", 4, u32(64)) + arch() +
        tensor("a.weight", 12, {256, 2}, 0) +
        tensor("b.weight", 0, {8}, 320), 64) + Bytes(352, 'x');
}
} // namespace fixture
