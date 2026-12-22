#pragma once

#include "execution.hpp"
#include "moe_audit.hpp"
#define NOMINMAX
#include <windows.h>
#include <memory>
#include <stdexcept>
#include <chrono>
#ifdef MIQOS_HOLDOUT
#include "holdout.hpp"
#endif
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
    optimization::Settings settings{};
    bool trial{};
#ifdef MIQOS_HOLDOUT
    bool direct{};
#endif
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
    bool gpu_cache{}, telemetry{};
    Bytes file_bytes{}, host_commit{}, lock_limit{};
    Cache cache = Cache::f16;
    moe::Manifest moe_plan{};
    wchar_t directory[2048]{};
};

// Keep the parent copy off the stack and transfer bytes, never pointers.
inline constexpr Count prompt_limit = 1u << 20;
struct Launch : Job {
    std::string prompt;
    std::vector<moe::Weight> weights;
};

struct Metrics {
    double dependency_ms{}, module_ms{}, backend_ms{};
    double load_ms{}, context_ms{}, first_ms{}, prompt_ms{}, generation_ms{};
    double early_ms{}, late_ms{};
    Count window{}, context_allocated{};
    Count input{}, output{}, samples{};
    moe::Evidence placement{};
    Bytes steady_commit{}, min_available{};
    Count page_faults{};
    Bytes view_bytes{}, locked_bytes{};
    Count lock_error{}, sampled_pages{}, valid_pages{}, faults_loaded{};
    bool mmap_supported{}, mlock_supported{}, host_buffer{}, async_upload{}, released{};
    bool cuda_compute{}, cuda_output{}, async_reported{};
    Bytes peak_ws{}, peak_commit{}, peak_local{}, peak_shared{};
    Bytes steady_ws{}, steady_local{}, steady_shared{};
    Bytes unloaded_local{}, unloaded_shared{};
    Count gpu_samples{}, first_temp{}, last_temp{}, peak_temp{}, peak_power{}, limit_mw{};
    Count min_clock{}, max_clock{}, min_limit_mw{}, max_limit_mw{};
    int ac_start = -1, ac_end = -1;
    char token_hash[65]{};
};

struct Channel {
#ifdef MIQOS_HOLDOUT
    holdout::Trace held;
#endif
#ifdef MIQOS_PROBE
    probe::Trace trace;
#endif
    Job job;
    moe::Weight weights[256 * 18 + 3]{};
    char prompt[prompt_limit + 1]{};
    volatile LONG cancel{}, written{};
    // Set only while loading verified GPU modules or attaching the device.
    volatile LONG initializing_gpu{};
    volatile LONG load_confirmed{}, pinned_compute{}, pinned_output{}, async_used{};
    volatile LONG flash_confirmed{}, cache_confirmed{};
    char stream[256 * 1024]{};
    char error[512]{};
    char backend_error[768]{};
    Metrics stats{};
    Bytes reduced_gpu_cap{};
    bool complete{}, unavailable{};
};
static_assert(std::is_trivially_copyable_v<Channel>);

inline bool cancelled(Channel& c) {
    return InterlockedCompareExchange(&c.cancel, 0, 0) != 0;
}
void emit(Channel&, std::string_view);
struct Observation {
    std::chrono::steady_clock::time_point deadline;
    optimization::Sample sample;
    bool expired{};
};
int supervise(const Launch&, std::stop_token, Bytes* reduced_gpu_cap = nullptr, Observation* trial = nullptr,
              bool console_owned = false, bool* unavailable = nullptr, bool* gpu_init_failed = nullptr);
int serve(std::wstring_view, void (*adapter)(Channel&));
std::string digest(HANDLE file, const std::function<bool()>& abort = {});
std::string sha256(std::string_view);
AdapterIdentity identify(const HardwareProfile&, const MemoryRequest&);
void run_llama(Channel&);
void validate(const Plan&, const planning::Request&, Count tokens);
} // namespace miqos::execution
