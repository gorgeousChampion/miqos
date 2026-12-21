#pragma once

#include "session.hpp"
#include "packages.hpp"
#include "gpu_nvml.hpp"
#include <llama.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <psapi.h>
#include <io.h>
#include <fcntl.h>
#include <bit>
#include <thread>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <future>

namespace miqos::execution::llama {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class F> F symbol(HMODULE module, const char* name) {
    const auto address = GetProcAddress(module, name);
    require(address != nullptr, "Incomplete b13361 API.");
    return std::bit_cast<F>(address);
}

// Keep verified modules resident until worker exit. GGML's global registry
// references their code during static destruction. Never scan plugin paths.
struct Modules {
#ifdef MIQOS_PROBE
    double verify_ms{};
#endif
    std::vector<Handle> locks;
    fs::path dir;
    HMODULE base{}, registry{}, cpu{}, vk{}, llama{};

    Handle verify(const Asset& asset) const {
        const auto path = dir / asset.name;
        auto file = own(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
        BY_HANDLE_FILE_INFORMATION info{};
        require(GetFileInformationByHandle(file.get(), &info) && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
            && !info.nFileSizeHigh && info.nFileSizeLow == asset.bytes && digest(file.get()) == asset.sha256,
            "Engine DLL SHA-256 mismatch or unsafe path.");
        return file;
    }
    HMODULE load(const wchar_t* name, volatile LONG* phase) const {
        require(!GetModuleHandleW(name), "Preloaded engine DLL.");
        const auto path = dir / name;
        if (phase) InterlockedExchange(phase, 1);
        auto h = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) {
            const auto error = GetLastError();
            if (phase && error != ERROR_MOD_NOT_FOUND && error != ERROR_PROC_NOT_FOUND &&
                error != ERROR_DLL_INIT_FAILED && error != ERROR_BAD_EXE_FORMAT)
                InterlockedExchange(phase, 0);
            throw std::runtime_error("Cannot load verified module or dependency (Win32 " +
                                     std::to_string(error) + ").");
        }
        if (phase) InterlockedExchange(phase, 0);
        return h;
    }
    explicit Modules(const Job& j, volatile LONG* initializing) : dir(j.directory) {
        require(dir.is_absolute() && dir == fs::canonical(dir), "Engine directory changed.");
        locks.push_back(own(CreateFileW(dir.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr)));
        // Verify the entire selected set before loading anything. Overlap
        // the largest CUDA file with the rest, never split a file digest.
        const auto* selected = package(j.target);
        require(selected && selected->revision == "b13361", "Unsupported package.");
        std::future<Handle> cuda;
#ifdef MIQOS_PROBE
        const auto verify_start = probe::now();
#endif
        if (j.target == Target::cuda && j.threads > 1)
            for (const auto& a : selected->modules)
                if (a.role == Module::accelerator)
                    cuda = std::async(std::launch::async, [this, a] { return verify(a); });
        for (const auto& a : selected->modules)
            locks.push_back(a.role == Module::accelerator && cuda.valid() ? cuda.get() : verify(a));
#ifdef MIQOS_PROBE
        verify_ms = probe::now() - verify_start;
#endif
        bool past_cpu = false;
        for (const auto& a : selected->modules) {
            auto h = load(a.name, past_cpu && a.role != Module::engine ? initializing : nullptr);
            if (a.role == Module::cpu) past_cpu = true;
            switch (a.role) {
            case Module::dependency: break;
            case Module::base: base = h; break;
            case Module::registry: registry = h; break;
            case Module::cpu: cpu = h; break;
            case Module::accelerator: vk = h; break;
            case Module::engine: llama = h; break;
            }
        }
    }
};

struct Api : Modules {
    explicit Api(const Job& j, volatile LONG* initializing = nullptr) : Modules(j, initializing) {}
#define ENTRY(module, fn) decltype(&::fn) fn = symbol<decltype(&::fn)>(module, #fn)
    ENTRY(base, ggml_backend_dev_get_props);
    ENTRY(base, ggml_backend_cpu_buffer_type);
    ENTRY(base, ggml_backend_dev_buffer_type);
    ENTRY(base, ggml_backend_buffer_get_type);
    ENTRY(base, ggml_backend_buffer_is_host);
    ENTRY(base, ggml_backend_buffer_get_usage);
    ENTRY(base, ggml_backend_buffer_name);
    ENTRY(base, ggml_nbytes);
    ENTRY(llama, llama_max_tensor_buft_overrides);
    ENTRY(base, ggml_backend_reg_dev_count);
    ENTRY(base, ggml_backend_reg_dev_get);
    ENTRY(registry, ggml_backend_register);
    ENTRY(llama, llama_backend_init);
    ENTRY(llama, llama_backend_free);
    ENTRY(llama, llama_model_default_params);
    ENTRY(llama, llama_supports_mmap);
    ENTRY(llama, llama_supports_mlock);
    ENTRY(llama, llama_context_default_params);
    ENTRY(llama, llama_model_load_from_file_ptr);
    ENTRY(llama, llama_model_free);
    ENTRY(llama, llama_model_get_vocab);
    ENTRY(llama, llama_model_n_layer);
    ENTRY(llama, llama_init_from_model);
    ENTRY(llama, llama_free);
    ENTRY(llama, llama_n_ctx);
#ifdef MIQOS_PROBE
    ENTRY(base, ggml_backend_tensor_get);
#endif
#if defined(MIQOS_PROBE) || defined(MIQOS_HOLDOUT)
    ENTRY(llama, llama_get_memory);
    ENTRY(llama, llama_memory_clear);
#endif
    ENTRY(llama, llama_n_threads);
    ENTRY(llama, llama_n_threads_batch);
    ENTRY(llama, llama_n_batch);
    ENTRY(llama, llama_n_ubatch);
    ENTRY(llama, llama_tokenize);
    ENTRY(llama, llama_vocab_n_tokens);
    ENTRY(llama, llama_vocab_is_eog);
    ENTRY(llama, llama_token_to_piece);
    ENTRY(llama, llama_batch_ext_init);
    ENTRY(llama, llama_batch_ext_free);
    ENTRY(llama, llama_batch_ext_clear);
    ENTRY(llama, llama_batch_ext_add_token);
    ENTRY(llama, llama_batch_ext_set_pos);
    ENTRY(llama, llama_batch_ext_set_output_logits);
    ENTRY(llama, llama_process);
    ENTRY(llama, llama_get_logits_ith);
    ENTRY(llama, llama_synchronize);
    ENTRY(llama, llama_log_set);
#undef ENTRY
    ggml_backend_reg_t attach(HMODULE dll) {
        if (dll == cpu) require(symbol<int (*)()>(dll, "ggml_backend_score")() > 0,
                                "CPU instruction requirements failed.");
        auto reg = symbol<ggml_backend_reg_t (*)()>(dll, "ggml_backend_init")();
        require(reg && ggml_backend_reg_dev_count(reg), "No device supported by the installed backend.");
        ggml_backend_register(reg);
        return reg;
    }
    ggml_backend_dev_t select(const std::string& pci) {
        const auto reg = attach(vk);
        ggml_backend_dev_t selected{};
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            auto device = ggml_backend_reg_dev_get(reg, i);
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(device, &props);
            if (props.type != GGML_BACKEND_DEVICE_TYPE_GPU || !props.device_id) continue;
            const std::string_view id = props.device_id;
            if (!id.ends_with(":" + pci)) continue;
            require(!selected, "Ambiguous compute backend PCI address.");
            selected = device;
        }
        require(selected, "Installed compute backend did not confirm the selected PCI device.");
        return selected;
    }
};

inline GpuInfo selected_gpu(const HardwareProfile& h, const Job& j) {
    if (!j.need.luid) return {};
    const auto& adapters = h.gpu.adapters;
    const auto it = std::find_if(adapters.begin(), adapters.end(), [&](const auto& g) {
        return g.adapter_luid == *j.need.luid;
    });
    require(identify(h, j.need) == j.identity, "Hardware identity changed.");
    return *it;
}

inline HardwareProfile snapshot(const Job& j) {
    auto hw = detect_hardware(j.need.luid ? (j.telemetry ? GpuProbe::include_nvml : GpuProbe::windows) :
                                            GpuProbe::passive);
    require(std::holds_alternative<HardwareProfile>(hw), "Cannot revalidate hardware.");
    return std::get<HardwareProfile>(std::move(hw));
}

struct Guard {
    Channel& channel;
    Resources limits;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    std::atomic_bool decoding{};
    std::mutex measurements;
    std::jthread sampler;

    Guard(Channel& c, const HardwareProfile& hw) : channel(c), limits(budget_resources(hw, c.job.policy)) {
        const auto& j = c.job;
        Resources parent{j.ram, {}, j.parent};
        if (j.need.luid) {
            parent.options.push_back(j.gpu);
            Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
            require(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
                SUCCEEDED(factory->EnumAdapterByLuid(std::bit_cast<LUID>(*j.need.luid), IID_PPV_ARGS(&adapter))),
                "Cannot monitor engine GPU usage.");
        }
        if (!parent.fits_in_engine(j.need, GetCurrentProcessId(), &limits)) {
            // Retry only a known, reduced combined GPU allowance before
            // loading. Unknown readings, host pressure and crashes fail closed.
            for (const auto& o : limits.options) {
                if (j.need.luid == o.adapter_luid && o.memory.headroom_bytes &&
                    o.memory.allowed_bytes < j.need.local_bytes + j.need.non_local_bytes &&
                    o.non_local_limit_bytes >= j.need.non_local_bytes &&
                    limits.ram.allowed_bytes >= j.need.host_bytes + j.need.non_local_bytes)
                    c.reduced_gpu_cap = o.memory.allowed_bytes;
            }
            throw std::runtime_error("Budget changed or is unknown in the engine process. Replan.");
        }
        MEMORYSTATUSEX system{};
        system.dwLength = sizeof(system);
        require(GlobalMemoryStatusEx(&system), "Cannot recheck system commit.");
        Bytes remaining = std::min<Bytes>(system.ullAvailPageFile, j.policy.ram.cap_bytes);
        require(j.host_commit && j.host_commit <= j.need.host_bytes, "Missing host commit allowance.");
        for (Bytes cost : {j.host_commit, j.need.non_local_bytes, j.need.local_bytes}) {
            require(cost <= remaining, "Insufficient commit allowance including potential graphics backing store.");
            remaining -= cost;
        }
        limits.ram.allowed_bytes = std::min(j.ram.allowed_bytes, limits.ram.allowed_bytes);
        for (auto& o : limits.options) {
            if (j.need.luid != o.adapter_luid) continue;
            o.memory.allowed_bytes = std::min(o.memory.allowed_bytes, j.gpu.memory.allowed_bytes);
            o.non_local_limit_bytes = std::min(o.non_local_limit_bytes, j.gpu.non_local_limit_bytes);
            o.host_limit_bytes = std::min(o.host_limit_bytes, j.gpu.host_limit_bytes);
        }
        require(measure(), "Initial resource check failed.");
        sampler = std::jthread([this](std::stop_token stop) {
            while (!stop.stop_requested()) {
                if (!measure()) {
                    InterlockedExchange(&channel.cancel, 1);
                    break;
                }
                std::this_thread::sleep_for(20ms);
            }
        });
    }

    bool measure(bool last = false) {
        std::lock_guard lock(measurements);
        auto& s = channel.stats;
        PROCESS_MEMORY_COUNTERS_EX p{};
        MEMORYSTATUSEX system{};
        system.dwLength = sizeof(system);
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&p), sizeof(p)) ||
            !GlobalMemoryStatusEx(&system)) return false;
        s.page_faults = p.PageFaultCount;
        s.min_available = s.min_available ? std::min<Bytes>(s.min_available, system.ullAvailPhys) : system.ullAvailPhys;
        s.peak_ws = std::max<Bytes>(s.peak_ws, p.PeakWorkingSetSize);
        s.peak_commit = std::max<Bytes>(s.peak_commit, p.PeakPagefileUsage);
        MemoryRequest use{p.WorkingSetSize, 0, 0, channel.job.need.luid};
        if (adapter) {
            DXGI_QUERY_VIDEO_MEMORY_INFO a{}, b{};
            if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &a)) ||
                FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &b))) return false;
            use.local_bytes = a.CurrentUsage;
            use.non_local_bytes = b.CurrentUsage;
            if (a.CurrentUsage > a.Budget || b.CurrentUsage > b.Budget ||
                a.Budget - a.CurrentUsage < channel.job.policy.gpu.reserve_bytes + channel.job.gpu.memory.margin_bytes)
                return false;
        }
        s.peak_local = std::max(s.peak_local, use.local_bytes);
        s.peak_shared = std::max(s.peak_shared, use.non_local_bytes);
        if (decoding) {
            ++s.samples;
            s.steady_commit += p.PrivateUsage;
            s.steady_ws += p.WorkingSetSize;
            s.steady_local += use.local_bytes;
            s.steady_shared += use.non_local_bytes;
        }
        if (last) {
            s.unloaded_local = use.local_bytes;
            s.unloaded_shared = use.non_local_bytes;
        }
        return limits.fits(use) && system.ullAvailPageFile >= limits.ram.margin_bytes && system.ullAvailPhys >=
            channel.job.policy.ram.reserve_bytes + limits.ram.margin_bytes;
    }

    void finish() {
        sampler.request_stop();
        sampler.join();
        require(measure(true) && !cancelled(channel), "Cancelled or insufficient runtime memory.");
        auto& s = channel.stats;
        if (s.samples) {
            s.steady_commit /= s.samples;
            s.steady_ws /= s.samples;
            s.steady_local /= s.samples;
            s.steady_shared /= s.samples;
        }
    }
};
} // namespace miqos::execution::llama
