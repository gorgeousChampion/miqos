#pragma once
// Only the isolated 021 executable includes these fixed-size diagnostics.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace miqos::holdout {
inline long long counter() {
    LARGE_INTEGER t{};
    if (!QueryPerformanceCounter(&t)) throw std::runtime_error("Missing performance counter.");
    return t.QuadPart;
}

struct Trace {
    float logits[65536]{}, error{};
    int prompt[512]{}, generated[64]{};
    unsigned vocab{}, compared{}, mismatches{};
    long long first{}, end{};
};

inline void report(const Trace& t, bool direct, unsigned input, unsigned output, std::string_view answer) {
    if (input > std::size(t.prompt) || output > std::size(t.generated) || t.vocab > std::size(t.logits))
        throw std::runtime_error("Invalid validation evidence size.");
    const auto hex = [](const void* data, size_t bytes) {
        constexpr char digit[] = "0123456789abcdef";
        std::string text(2 * bytes, '0');
        const auto* raw = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < bytes; ++i) {
            text[i*2] = digit[raw[i] >> 4];
            text[i*2+1] = digit[raw[i] & 15];
        }
        return text;
    };
    std::fprintf(stderr, "\nHELD direct=%d compared=%u mismatches=%u error=%.9g first=%lld end=%lld\n",
                 int(direct), t.compared, t.mismatches, t.error, t.first, t.end);
    std::fprintf(stderr, "INPUT %s\nOUTPUT %s\nANSWER %s\nLOGITS %s\n",
                 hex(t.prompt, input*sizeof(int)).c_str(), hex(t.generated, output*sizeof(int)).c_str(),
                 hex(answer.data(), answer.size()).c_str(), hex(t.logits, t.vocab*sizeof(float)).c_str());
}
} // namespace miqos::holdout
