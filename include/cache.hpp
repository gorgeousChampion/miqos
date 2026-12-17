#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace miqos::planning {

// These identifiers never cross the ggml ABI. Each entry describes both
// physical rows, including scales, and the kernel requirement of the pair.
enum class Precision { f16, bf16, q8, q4 };
enum class Cache { f16, bf16, q8_f16, q8, q8_q4, q4 };
struct Row {
    Precision type;
    unsigned elements, bytes;
    std::string_view name;
};
struct CacheProfile {
    Cache id;
    std::wstring_view option;
    std::string_view label, method;
    Row key, value;
    bool flash;
};

inline constexpr Row fp16{Precision::f16, 1, 2, "F16"}, bf16{Precision::bf16, 1, 2, "BF16"},
                     q8{Precision::q8, 32, 34, "Q8_0"}, q4{Precision::q4, 32, 18, "Q4_0"};
inline constexpr CacheProfile profiles[] = {
    {Cache::f16, L"f16", "FP16", "standard", fp16, fp16, false},
    {Cache::bf16, L"bf16", "BF16", "bfloat16", bf16, bf16, false},
    {Cache::q8_f16, L"q8-f16", "Q8_0 keys / FP16 values", "quantized keys", q8, fp16, false},
    {Cache::q8, L"q8", "Q8_0", "Flash Attention", q8, q8, true},
    {Cache::q8_q4, L"q8-q4", "Q8_0 keys / Q4_0 values", "Flash Attention", q8, q4, true},
    {Cache::q4, L"q4", "Q4_0", "Flash Attention", q4, q4, true},
};
inline constexpr const CacheProfile* profile(Cache id) {
    for (const auto& p : profiles) if (p.id == id) return &p;
    return nullptr;
}
inline constexpr const CacheProfile* profile(std::string_view label, std::string_view method) {
    for (const auto& p : profiles) if (p.label == label && p.method == method) return &p;
    return nullptr;
}

struct DenseCache {
    std::uint64_t layers, heads, kv_heads, key_width, value_width;
    std::uint64_t context, sequences, device_layers;
};
struct CacheStorage {
    std::uint64_t cells, keys, values, host, device;
    std::uint64_t host_rotation, device_rotation, tables;
};
// b13361 dense, non-shared, uniform layers only. Null means incompatible
// geometry, an unknown pair or unrepresentable storage.
[[nodiscard]] std::optional<CacheStorage> cache_storage(DenseCache, Cache);

} // namespace miqos::planning
