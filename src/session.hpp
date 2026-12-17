#pragma once

#include "execution.hpp"
#define NOMINMAX
#include <windows.h>
#include <memory>
#include <stdexcept>
#ifdef MIQOS_PROBE
#include "probe.hpp"
#endif

namespace miqos::execution {
using namespace planning;
using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
inline Handle own(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Windows handle unavailable, error " + std::to_string(GetLastError()));
    return {h, CloseHandle};
}

struct AdapterIdentity {
    unsigned vendor{}, device{};
    char pci[16]{};
    bool operator==(const AdapterIdentity&) const = default;
};

struct Job {
#ifdef MIQOS_PROBE
    probe::Options probe_options;
#endif
    ResourcePolicy policy{};
    MemoryRequest need{};
    Budget ram{};
    GpuOption gpu{};
    AdapterIdentity identity{};
    DWORD parent{};
    HANDLE file{};
    Count context{}, tokens{}, threads{}, layers{}, offload{};
    Target target = Target::cpu;
    bool gpu_cache{}, telemetry{}, q8_keys{};
    wchar_t directory[2048]{};
    char prompt[8193]{};
};

struct Metrics {
    double load_ms{}, context_ms{}, first_ms{}, prompt_ms{}, generation_ms{};
    double early_ms{}, late_ms{};
    Count window{}, context_allocated{};
    Count input{}, output{}, samples{};
    Bytes peak_ws{}, peak_commit{}, peak_local{}, peak_shared{};
    Bytes steady_ws{}, steady_local{}, steady_shared{};
    Bytes unloaded_local{}, unloaded_shared{};
    Count gpu_samples{}, first_temp{}, last_temp{}, peak_temp{}, peak_power{}, limit_mw{};
    Count min_clock{}, max_clock{}, min_limit_mw{}, max_limit_mw{};
    int ac_start = -1, ac_end = -1;
};

struct Channel {
#ifdef MIQOS_PROBE
    probe::Trace trace;
#endif
    Job job;
    volatile LONG cancel{}, written{};
    char stream[256 * 1024]{};
    char error[512]{};
    char backend_error[768]{};
    Metrics stats{};
    Bytes reduced_gpu_cap{};
    bool complete{};
};
static_assert(std::is_trivially_copyable_v<Channel>);

inline bool cancelled(Channel& c) {
    return InterlockedCompareExchange(&c.cancel, 0, 0) != 0;
}
void emit(Channel&, std::string_view);
int supervise(const Job&, std::stop_token, Bytes* reduced_gpu_cap = nullptr);
int serve(std::wstring_view, void (*adapter)(Channel&));
std::string digest(HANDLE file);
AdapterIdentity identify(const HardwareProfile&, const MemoryRequest&);
void run_llama(Channel&);
void validate(const Plan&, const planning::Request&, Count tokens);
} // namespace miqos::execution
