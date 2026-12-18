#pragma once
// This header and its environment options are exclusive to calibration_probe.
#include <chrono>
#include <charconv>
#include <cstdio>
#include "kv_quality.hpp"

namespace miqos::execution::probe {
inline double now() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline const double start = now();

struct Options {
    unsigned batch = 128, micro = 128;
    bool flash{}, idle{}, quality{}, parity{};
    unsigned depth{};
    DWORD_PTR mask{};
    char warm[2][8193]{};
    double parent_profile{}, inspect{}, planning{}, launch{};
};

struct Timing {
    unsigned input{}, output{};
    double prompt{}, first{}, decode{}, total{}, cpu_ms{};
};

inline double cpu_ms() {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        throw std::runtime_error("Cannot sample worker CPU time.");
    auto ticks = [](FILETIME t) { return (ULONG64(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    return double(ticks(kernel) + ticks(user)) / 10000.0;
}

// Bounded test-only diagnostics for short, single-batch parity prompts.
struct Parity {
    static constexpr unsigned max_vocab = 65536, max_prompt = 128;
    float first[max_vocab]{}, direct[max_vocab]{};
    int input[max_prompt]{}, route[64][max_prompt * 8]{};
    unsigned vocab{}, count{}, layers{}, rows[64]{}, compared{}, mismatches{};
    float max_error{};
};

struct Trace {
    Parity parity;
    Quality quality;
    double entry{}, verify{}, modules{}, identity{}, init{}, refresh{}, guard{}, load_start{}, cleanup{}, end{};
    Timing requests[3]{};
    int tokens[3][2048]{};
    DWORD_PTR affinity{};
    char placement[4096]{};
    volatile LONG completed{};
};

inline unsigned number(const char* name, unsigned fallback) {
    char text[32]{};
    auto n = GetEnvironmentVariableA(name, text, sizeof(text));
    if (!n) return fallback;
    unsigned result{};
    if (n < sizeof(text)) {
        auto r = std::from_chars(text, text + n, result);
        if (r.ec == std::errc{} && r.ptr == text + n) return result;
    }
    throw std::runtime_error("Invalid probe option.");
}

inline void configure(Options& o, bool cuda) {
    o.batch = number("MIQOS_BATCH", 128);
    o.micro = number("MIQOS_MICRO", 128);
    o.flash = o.flash || number("MIQOS_FLASH", 0) == 1;
    if (!o.micro || o.micro > o.batch || o.batch > 128 || (o.flash && !cuda))
        throw std::runtime_error("Probe outside measured workspace envelope.");
    o.quality = number("MIQOS_QUALITY", 0) == 1;
    o.parity = number("MIQOS_PARITY", 0) == 1;
    if (o.parity && !o.quality) throw std::runtime_error("Parity requires quality replay.");
    o.depth = number("MIQOS_DEPTH", 0);
    o.mask = number("MIQOS_MASK", 0);
    o.idle = number("MIQOS_IDLE", 0) == 1;
    if (GetEnvironmentVariableA("MIQOS_SECOND", o.warm[0], 8193) >= 8193 ||
        GetEnvironmentVariableA("MIQOS_THIRD", o.warm[1], 8193) >= 8193)
        throw std::runtime_error("Oversized warm prompt.");
    if ((o.depth && !o.quality) || (o.quality && (o.warm[0][0] || o.idle)))
        throw std::runtime_error("Quality measurement requires a separate cold request.");
}

inline void publish(Trace& t, LONG& reported) {
    auto n = InterlockedCompareExchange(&t.completed, 0, 0);
    while (reported < n && reported < 3) {
        const auto& s = t.requests[reported];
        std::fprintf(stderr, "\nREQUEST id=%ld input=%u output=%u prompt_ms=%.3f first_ms=%.3f "
                     "decode_ms=%.3f total_ms=%.3f cpu_ms=%.3f\n",
                     reported, s.input, s.output, s.prompt, s.first, s.decode, s.total, s.cpu_ms);
        std::fflush(stderr);
        ++reported;
    }
}

inline void report(const Trace& t, const Options& o, std::string_view output) {
    if (o.parity) {
        const auto& p = t.parity;
        if (p.count > p.max_prompt || p.vocab > p.max_vocab || p.layers > std::size(p.route))
            throw std::runtime_error("Invalid parity dimensions.");
        for (unsigned i = 0; i < p.layers; ++i)
            if (p.rows[i] > p.max_prompt) throw std::runtime_error("Invalid routing dimensions.");
        std::fprintf(stderr, "\nDIRECT compared=%u mismatches=%u max_error=%.9g\nINPUT", p.compared, p.mismatches, p.max_error);
        for (unsigned i = 0; i < p.count; ++i) std::fprintf(stderr, " %d", p.input[i]);
        for (unsigned i = 0; i < p.layers; ++i) {
            std::fprintf(stderr, "\nROUTE");
            for (unsigned j = 0; j < p.rows[i] * 8; ++j) std::fprintf(stderr, " %d", p.route[i][j]);
        }
        for (auto* row : {p.first, p.direct}) {
            std::fprintf(stderr, "\n%s", row == p.first ? "FIRST" : "REFERENCE");
            for (unsigned i = 0; i < p.vocab; ++i) std::fprintf(stderr, " %.9g", row[i]);
        }
    }
    if (o.quality) {
        const auto& q = t.quality;
        std::fprintf(stderr, "\nQUALITY prompt=%.64s labels=%u nll=%.10f positions=%u,%u,%u\nMASS",
                     q.prompt_hash, q.labels, q.mean_nll, q.positions[0], q.positions[1], q.positions[2]);
        for (double mass : q.probability) std::fprintf(stderr, " %.12g", mass);
        std::fprintf(stderr, "\nANSWER ");
        for (unsigned char byte : output) std::fprintf(stderr, "%02x", static_cast<unsigned>(byte));
    }
    for (LONG i = 0; i < t.completed && i < 3; ++i) {
        std::fprintf(stderr, "\nTOKENS %ld", i);
        for (unsigned n = 0; n < t.requests[i].output && n < 2048; ++n)
            std::fprintf(stderr, " %d", t.tokens[i][n]);
    }
    std::fprintf(stderr, "\n%.4095s", t.placement);
    std::fprintf(stderr, "\nTRACE parent_ms=%.3f inspect_ms=%.3f plan_ms=%.3f spawn_ms=%.3f "
                 "hash_ms=%.3f modules_ms=%.3f identity_ms=%.3f init_ms=%.3f fresh_ms=%.3f guard_ms=%.3f "
                 "before_load_ms=%.3f teardown_ms=%.3f exit_ms=%.3f batch=%u micro=%u flash=%u mask=%llu affinity=%llu\n",
                 o.parent_profile, o.inspect, o.planning, t.entry - o.launch,
                 t.verify, t.modules, t.identity, t.init, t.refresh, t.guard, t.load_start - start,
                 t.end - t.cleanup, now() - t.end, o.batch, o.micro, unsigned(o.flash),
                 static_cast<unsigned long long>(o.mask), static_cast<unsigned long long>(t.affinity));
}
} // namespace miqos::execution::probe
