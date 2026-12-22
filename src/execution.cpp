#include "session.hpp"
#include "gpu_nvml.hpp"
#include <psapi.h>
#include "packages.hpp"
#include "profiles.hpp"
#include "tuning.hpp"

#include <bcrypt.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <iomanip>

namespace miqos::execution {
namespace {
using namespace std::chrono;
namespace fs = std::filesystem;

void check(bool success, const char* message) {
    if (!success) throw std::runtime_error(message);
}

struct View {
    Channel* data;
    explicit View(HANDLE h) : data(static_cast<Channel*>(MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, sizeof(Channel)))) {
        check(data, "Cannot map private worker channel.");
    }
    ~View() { UnmapViewOfFile(data); }
};

struct Attributes {
    alignas(void*) std::byte storage[512]{};
    LPPROC_THREAD_ATTRIBUTE_LIST list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage);
    Attributes() {
        SIZE_T size = sizeof(storage);
        check(InitializeProcThreadAttributeList(list, 1, 0, &size), "Cannot restrict inherited handles.");
    }
    ~Attributes() { DeleteProcThreadAttributeList(list); }
};

volatile LONG interrupted{};
BOOL WINAPI stop_console(DWORD code) {
    if (code != CTRL_C_EVENT && code != CTRL_BREAK_EVENT) return FALSE;
    InterlockedExchange(&interrupted, 1);
    return TRUE;
}
struct Console {
    Console() {
        InterlockedExchange(&interrupted, 0);
        check(SetConsoleCtrlHandler(stop_console, TRUE), "Cannot register cancellation.");
    }
    ~Console() { SetConsoleCtrlHandler(stop_console, FALSE); }
};

std::wstring environment(optimization::Loading mode) {
    // Never inherit plugin, DLL search, OpenMP or driver overrides.
    std::wstring block;
    if (mode == optimization::Loading::pageable) block = std::wstring(L"GGML_CUDA_NO_PINNED=1") + wchar_t{};
    for (auto key : {L"LOCALAPPDATA", L"SystemRoot", L"TEMP", L"TMP", L"USERPROFILE"}) {
        wchar_t value[4096]{};
        DWORD n = GetEnvironmentVariableW(key, value, 4096);
        if (n && n < 4096) {
            block += key;
            block += L"=";
            block += value;
            block.push_back(0);
        }
    }
    block.push_back(0);
    return block;
}

void report(const Metrics& s, const Job& j) {
    std::cout << "\nllama.cpp b13361  " << (j.target == Target::cuda ? "CUDA" : j.need.luid ? "Vulkan" : "CPU")
        << "  context=" << j.context << " allocated_ctx=" << s.context_allocated
        << " threads=" << j.threads << " offload=" << j.offload
        << " cache=" << profile(j.cache)->key.name << "/" << profile(j.cache)->value.name << " gpu_cache=" << j.gpu_cache
        << "\n" << std::fixed << std::setprecision(3)
        << "dependency_ms=" << s.dependency_ms << " modules_including_verify_ms=" << s.module_ms
        << " device_init_ms=" << s.backend_ms << '\n'
        << "load_ms=" << s.load_ms << " context_ms=" << s.context_ms << " first_ms=" << s.first_ms
        << " prompt_ms=" << s.prompt_ms << " generation_ms=" << s.generation_ms
        << "\ninput=" << s.input << " output=" << s.output;
    if (s.prompt_ms > 0) std::cout << " prompt_tok_s=" << s.input * 1000.0 / s.prompt_ms;
    if (s.output > 1 && s.generation_ms > 0)
        std::cout << " generation_tok_s=" << (s.output - 1) * 1000.0 / s.generation_ms;
    if (s.window && s.early_ms > 0 && s.late_ms > 0)
        std::cout << " window=" << s.window << " early_tok_s=" << s.window * 1000.0 / s.early_ms
                  << " late_tok_s=" << s.window * 1000.0 / s.late_ms;
    std::cout << " ac_start=" << s.ac_start << " ac_end=" << s.ac_end;
    std::cout << "\npredicted_host=" << j.need.host_bytes << " predicted_local=" << j.need.local_bytes
        << " predicted_shared=" << j.need.non_local_bytes
        << "\npeak_ws=" << s.peak_ws << " peak_commit=" << s.peak_commit
        << " peak_local=" << s.peak_local << " peak_shared=" << s.peak_shared
        << "\nsteady_samples=" << s.samples << " steady_ws=" << s.steady_ws
        << " steady_local=" << s.steady_local << " steady_shared=" << s.steady_shared
        << "\nunloaded_local=" << s.unloaded_local << " unloaded_shared=" << s.unloaded_shared << '\n';
    std::cout << "MEMORY strategy=" << optimization::name(j.settings.loading)
              << " mmap_supported=" << s.mmap_supported << " mlock_supported=" << s.mlock_supported
              << " view_bytes=" << s.view_bytes << " lock_requested=" << j.lock_limit
              << " locked_bytes=" << s.locked_bytes << " lock_error=" << s.lock_error
              << " sampled_pages=" << s.sampled_pages << " valid_pages=" << s.valid_pages
              << " released=" << s.released << " host_buffer_cap=" << s.host_buffer
              << " cuda_compute=" << s.cuda_compute << " cuda_output=" << s.cuda_output
              << " async_reported=" << s.async_reported
              << " async_cap=" << s.async_upload << " commit_host_bound=" << j.host_commit
              << " load_faults=" << s.faults_loaded << " total_faults=" << s.page_faults
              << " private_mean=" << s.steady_commit << " available_min=" << s.min_available << '\n';
    if (j.lock_limit && !s.locked_bytes) std::cout << "Lock unavailable. Continued with unlocked pages.\n";
    if (j.moe_plan.count) {
        const auto& e = s.placement;
        std::cout << "MOE requested_blocks=" << (j.offload ? j.offload - 1 : 0)
                  << " effective_blocks=" << e.gpu_blocks << " cpu_prefix=" << j.moe_plan.cpu_prefix
                  << " verified=" << e.verified << " host_buffer=" << e.host_buffer
                  << " device_buffer=" << (e.device_buffer[0] ? e.device_buffer : "none")
                  << " host_weights=" << e.host_bytes << " device_weights=" << e.device_bytes
                  << " steady_commit=" << s.steady_commit << " faults=" << s.page_faults
                  << " min_available=" << s.min_available << '\n';
        for (Count i = 0; i < moe::roles; ++i)
            std::cout << moe::labels[i] << "_cpu=" << e.host[i] << " " << moe::labels[i] << "_gpu=" << e.device[i] << ' ';
        std::cout << '\n';
    }
    if (s.gpu_samples) {
        std::cout << "gpu_samples=" << s.gpu_samples;
        if (s.first_temp) std::cout << " start_deciC=" << s.first_temp;
        if (s.last_temp) std::cout << " end_deciC=" << s.last_temp;
        if (s.peak_temp) std::cout << " max_deciC=" << s.peak_temp;
        if (s.peak_power) std::cout << " max_mW=" << s.peak_power;
        if (s.limit_mw) std::cout << " limit_mW=" << s.limit_mw << " limit_min_mW=" << s.min_limit_mw
                                  << " limit_max_mW=" << s.max_limit_mw;
        if (s.max_clock) std::cout << " min_MHz=" << s.min_clock << " max_MHz=" << s.max_clock;
        std::cout << '\n';
    }
}
} // namespace

AdapterIdentity identify(const HardwareProfile& hw, const MemoryRequest& need) {
    if (!need.luid) return {};
    const auto& adapters = hw.gpu.adapters;
    const auto matches = [&](const auto& g) { return g.adapter_luid == *need.luid; };
    check(hw.gpu.discovery_complete && std::count_if(adapters.begin(), adapters.end(), matches) == 1,
          "Selected adapter missing or ambiguous.");
    const auto& gpu = *std::find_if(adapters.begin(), adapters.end(), matches);
    AdapterIdentity id{gpu.vendor_id, gpu.device_id};
    check(gpu.kind == GpuKind::discrete && gpu.physical_adapter_count == 1 &&
          !gpu.pci_address.empty() && gpu.pci_address.size() < sizeof(id.pci) &&
          std::count_if(adapters.begin(), adapters.end(), [&](const auto& g) {
              return g.pci_address == gpu.pci_address;
          }) == 1, "Selected GPU changed or PCI identity is ambiguous.");
    std::copy(gpu.pci_address.begin(), gpu.pci_address.end(), id.pci);
    return id;
}

namespace {
std::string hex_digest(const UCHAR (&bytes)[32]) {
    std::string hex;
    for (auto b : bytes) {
        constexpr char alphabet[] = "0123456789abcdef";
        hex += alphabet[b >> 4];
        hex += alphabet[b & 15];
    }
    return hex;
}
}

std::string sha256(std::string_view text) {
    UCHAR bytes[32]{};
    check(text.size() <= MAXDWORD && BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
          reinterpret_cast<PUCHAR>(const_cast<char*>(text.data())), static_cast<ULONG>(text.size()), bytes, 32) == 0,
          "SHA-256 failed.");
    return hex_digest(bytes);
}

std::string digest(HANDLE file, const std::function<bool()>& abort) {
    struct Hash {
        BCRYPT_HASH_HANDLE h{};
        ~Hash() { if (h) BCryptDestroyHash(h); }
    } hash;
    check(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash.h, nullptr, 0, nullptr, 0, 0) == 0,
          "SHA-256 initialization failed.");
    std::array<UCHAR, 65536> buffer;
    for (;;) {
        if (abort && abort()) {
            check(SetFilePointerEx(file, {}, nullptr, FILE_BEGIN), "Cannot rewind interrupted digest.");
            return {};
        }
        DWORD n{};
        check(ReadFile(file, buffer.data(), static_cast<DWORD>(buffer.size()), &n, nullptr), "SHA-256 read failed.");
        if (!n) break;
        check(BCryptHashData(hash.h, buffer.data(), n, 0) == 0, "SHA-256 update failed.");
    }
    UCHAR bytes[32]{};
    check(BCryptFinishHash(hash.h, bytes, 32, 0) == 0 && SetFilePointerEx(file, {}, nullptr, FILE_BEGIN),
          "SHA-256 verification failed.");
    return hex_digest(bytes);
}

void emit(Channel& c, std::string_view piece) {
    auto pos = c.written;
    if (pos < 0 || static_cast<size_t>(pos) > sizeof(c.stream) ||
        piece.size() > sizeof(c.stream) - pos) throw std::runtime_error("Stream size limit exceeded.");
    for (unsigned char b : piece) {
        if ((b >= 32 && b != 127) || b == '\n' || b == '\t') c.stream[pos++] = static_cast<char>(b);
    }
    InterlockedExchange(&c.written, pos);
}

int supervise(const Launch& j, std::stop_token stop, Bytes* reduced_gpu_cap, Observation* trial, bool console_owned,
              bool* unavailable, bool* gpu_init_failed) {
    if (gpu_init_failed) *gpu_init_failed = false;
    std::optional<Console> console;
    if (!console_owned) console.emplace();
    const auto started = steady_clock::now();
    auto elapsed_ms = [&] { return duration<double, std::milli>(steady_clock::now() - started).count(); };
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    auto mapping = own(CreateFileMappingW(INVALID_HANDLE_VALUE, &inherit, PAGE_READWRITE, 0, sizeof(Channel), nullptr));
    View view(mapping.get());
    Channel& c = *new (view.data) Channel{};
    c.job = j;
    check(j.weights.size() == j.moe_plan.count && j.weights.size() <= std::size(c.weights),
          "Invalid static placement manifest.");
    std::copy(j.weights.begin(), j.weights.end(), c.weights);
    check(j.prompt.size() <= prompt_limit && j.prompt.find('\0') == std::string::npos, "Invalid prompt bytes.");
    std::copy(j.prompt.begin(), j.prompt.end(), c.prompt);
    HANDLE copy{};
    check(DuplicateHandle(GetCurrentProcess(), j.file, GetCurrentProcess(), &copy, GENERIC_READ, TRUE, 0),
          "Cannot pass model handle.");
    auto file = own(copy);
    c.job.file = copy;
    HANDLE handles[]{mapping.get(), copy};
    Attributes attrs;
    check(UpdateProcThreadAttribute(attrs.list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles,
        sizeof(handles), nullptr, nullptr), "Cannot isolate worker handles.");
    auto job = own(CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limits.BasicLimitInformation.ActiveProcessLimit = 1;
    // Job limits constrain private commit, which can include WDDM backing
    // store. Apply the user's cap here and the tighter resident allowance
    // to the working set plus non-local graphics inside the worker.
    limits.ProcessMemoryLimit = j.policy.ram.cap_bytes;
    check(SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)),
          "Cannot restrict the engine job.");
    wchar_t exe[32768]{}, system[512]{};
    auto n = GetModuleFileNameW(nullptr, exe, 32768);
    auto len = GetSystemDirectoryW(system, 512);
    check(n && n < 32768 && len && len < 512, "Cannot resolve the trusted executable.");
    auto args = L"miqos --worker " + std::to_wstring(reinterpret_cast<uintptr_t>(mapping.get()));
    auto env = environment(j.settings.loading);
    STARTUPINFOEXW start{};
    start.StartupInfo.cb = sizeof(start);
    start.lpAttributeList = attrs.list;
    PROCESS_INFORMATION pi{};
    const DWORD priority = j.policy.responsiveness == Responsiveness::responsive ?
        BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS;
#ifdef MIQOS_PROBE
    c.job.probe_options.launch = probe::now();
    LONG reported{};
#endif
    check(CreateProcessW(exe, args.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW |
        EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | priority, env.data(), system,
        &start.StartupInfo, &pi), "Worker creation failed.");
    auto process = own(pi.hProcess);
    auto thread = own(pi.hThread);
    if (!AssignProcessToJobObject(job.get(), process.get()) || ResumeThread(thread.get()) == DWORD(-1)) {
        TerminateProcess(process.get(), 1);
        WaitForSingleObject(process.get(), 5000);
        throw std::runtime_error("Cannot start the isolated engine job.");
    }
    auto deadline = steady_clock::now() + minutes(5);
    LONG offset = 0;
    bool stopping = false;
    for (;;) {
        if (trial && steady_clock::now() >= trial->deadline) {
            trial->expired = true;
            InterlockedExchange(&c.cancel, 1);
            TerminateJobObject(job.get(), 2);
            check(WaitForSingleObject(process.get(), 5000) == WAIT_OBJECT_0, "Trial shutdown timed out.");
            return 1;
        }
        const auto status = WaitForSingleObject(process.get(), trial ? 2 : 15);
        check(status == WAIT_OBJECT_0 || status == WAIT_TIMEOUT, "Worker wait failed.");
        const auto end = InterlockedCompareExchange(&c.written, 0, 0);
        check(end >= offset && static_cast<size_t>(end) <= sizeof(c.stream), "Invalid worker output.");
        if (end > offset) {
            if (trial) {
                if (!offset) trial->sample.first_ms = elapsed_ms();
            } else std::cout.write(c.stream + offset, end - offset).flush();
            offset = end;
        }
#ifdef MIQOS_PROBE
        probe::publish(c.trace, reported);
#endif
        if (status == WAIT_OBJECT_0) break;
        if (!stopping && (stop.stop_requested() || !std::cout || InterlockedCompareExchange(&interrupted, 0, 0)
            || cancelled(c) || steady_clock::now() >= deadline)) {
            stopping = true;
            InterlockedExchange(&c.cancel, 1);
            deadline = steady_clock::now() + seconds(3);
        } else if (stopping && steady_clock::now() >= deadline) {
            TerminateJobObject(job.get(), 2);
            check(WaitForSingleObject(process.get(), 5000) == WAIT_OBJECT_0, "Worker shutdown timed out.");
            break;
        }
    }
    DWORD code{};
    check(GetExitCodeProcess(process.get(), &code), "Cannot check worker exit.");
    if (code || !c.complete || stopping || cancelled(c)) {
        // No retry for integrity failures, runtime pressure, partial
        // output, placement errors or a crash outside GPU initialization.
        if (gpu_init_failed && j.need.luid && !c.complete && !offset && !stopping &&
            !cancelled(c) && !stop.stop_requested() && !InterlockedCompareExchange(&interrupted, 0, 0) &&
            InterlockedCompareExchange(&c.initializing_gpu, 0, 0) == 1 &&
            (code == 1 || code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_ILLEGAL_INSTRUCTION))
            *gpu_init_failed = true;
        if (unavailable && code == 1 && !c.complete && !offset && !stopping && !cancelled(c) &&
            !stop.stop_requested() && j.settings.loading != optimization::Loading::copy && c.unavailable)
            *unavailable = true;
        if (reduced_gpu_cap && code == 1 && !c.complete && !offset && !stopping && !cancelled(c) &&
            !stop.stop_requested() && !InterlockedCompareExchange(&interrupted, 0, 0) &&
            j.need.luid && j.offload > 2 && c.reduced_gpu_cap &&
            c.reduced_gpu_cap < j.need.local_bytes + j.need.non_local_bytes)
            *reduced_gpu_cap = c.reduced_gpu_cap;
        std::cerr << "\nEngine stopped (exit " << code << "). ";
        if (c.error[0]) std::cerr << std::string_view(c.error, strnlen_s(c.error, sizeof(c.error)));
        else if (stopping || cancelled(c)) std::cerr << "Cancelled, timed out or resource pressure.";
        else std::cerr << "Initialization failed, memory exhausted or worker crashed.";
        if (c.stats.placement.problem[0])
            std::cerr << "\nUnverified weight: " << std::string_view(c.stats.placement.problem,
                strnlen_s(c.stats.placement.problem, sizeof(c.stats.placement.problem)));
        if (c.backend_error[0]) std::cerr << "\nBackend diagnostic: "
            << std::string_view(c.backend_error, strnlen_s(c.backend_error, sizeof(c.backend_error)));
        std::cerr << "\nObserved peaks (bytes) WS=" << c.stats.peak_ws << " private=" << c.stats.peak_commit
                  << " local=" << c.stats.peak_local << " shared=" << c.stats.peak_shared << '\n';
        return 1;
    }
#ifdef MIQOS_PROBE
    probe::report(c.trace, c.job.probe_options, {c.stream, static_cast<size_t>(offset)});
#endif
#ifdef MIQOS_HOLDOUT
    if (!trial) holdout::report(c.held, j.direct, c.stats.input, c.stats.output,
                                {c.stream, static_cast<size_t>(offset)});
#endif
    if (trial) {
        const auto& s = c.stats;
        trial->sample = {trial->sample.first_ms, elapsed_ms(), s.generation_ms, s.input, s.output,
                         std::string(s.token_hash, strnlen_s(s.token_hash, sizeof(s.token_hash))),
                         s.peak_ws, s.peak_local, s.peak_shared, s.peak_commit, s.min_limit_mw,
                         s.max_limit_mw, s.peak_temp, s.peak_power, s.min_clock, s.max_clock, s.ac_start, s.ac_end};
        trial->sample.prompt_ms = s.prompt_ms;
        trial->sample.load_ms = s.load_ms;
        // Supervisor first includes the worker's load-to-first interval.
        trial->sample.init_ms = std::max(0., trial->sample.first_ms - s.first_ms);
    } else if (j.tokens) report(c.stats, j);
    return std::cout.flush() ? 0 : 1;
}

int serve(std::wstring_view value, void (*adapter)(Channel&)) {
    std::size_t parsed{};
    const auto address = std::stoull(std::wstring(value), &parsed);
    check(parsed == value.size() && address, "Invalid worker channel.");
    View view(reinterpret_cast<HANDLE>(address));
    auto& c = *view.data;
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    try {
        check(SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32), "Cannot restrict DLL search.");
        check(adapter != nullptr, "Offline build. Fetch and configure the pinned SDK first.");
        DWORD_PTR mask = static_cast<DWORD_PTR>(c.job.settings.affinity);
#ifdef MIQOS_PROBE
        c.trace.entry = probe::now();
        mask = c.job.probe_options.mask;
#endif
        if (mask) {
            DWORD_PTR process{}, system{};
            check(SetProcessAffinityMask(GetCurrentProcess(), mask) &&
                GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process == mask,
                "Unable to restrict worker to requested CPU class.");
        }
        adapter(c);
        if (mask) {
            DWORD_PTR process{}, system{};
            check(GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && mask == process,
                  "Worker affinity changed.");
        }
#ifdef MIQOS_PROBE
        DWORD_PTR system{};
        check(GetProcessAffinityMask(GetCurrentProcess(), &c.trace.affinity, &system) &&
              (!mask || mask == c.trace.affinity), "Worker affinity changed.");
        c.trace.end = probe::now();
#endif
        c.complete = true;
        return 0;
    } catch (const std::exception& e) {
        strncpy_s(c.error, e.what(), _TRUNCATE);
        return 1;
    }
}

namespace {
// Only POD crosses the process boundary. The parent owns Windows budgets.
struct Reading {
    Bytes luid{}, bandwidth{};
    Count device{}, limit{}, draw{}, graphics{}, memory{}, temp{}, warning{};
    MemoryErrorDomain domain{};
    DeviceMemory ram{};
};
struct Snapshot {
    Count count{};
    Reading readings[32]{};
    double vendor_ms{};
};
struct Mapping {
    Snapshot* data;
    explicit Mapping(HANDLE h) : data(static_cast<Snapshot*>(MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, sizeof(Snapshot)))) {
        check(data, "Cannot map telemetry channel.");
    }
    ~Mapping() { UnmapViewOfFile(data); }
};

bool collect_vendor(std::vector<GpuInfo*>& devices, bool details) {
    SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
    auto mapping = own(CreateFileMappingW(INVALID_HANDLE_VALUE, &security, PAGE_READWRITE, 0, sizeof(Snapshot), nullptr));
    Mapping view(mapping.get());
    auto& snapshot = *new (view.data) Snapshot{};
    for (auto* gpu : devices)
        snapshot.readings[snapshot.count++] = {gpu->adapter_luid, 0, gpu->device_id};
    HANDLE inherited = mapping.get();
    Attributes attrs;
    check(UpdateProcThreadAttribute(attrs.list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &inherited,
          sizeof(inherited), nullptr, nullptr), "Cannot restrict telemetry handles.");
    auto job = own(CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limits.BasicLimitInformation.ActiveProcessLimit = 1;
    limits.ProcessMemoryLimit = 128 * mib;
    check(SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)),
          "Cannot restrict telemetry process.");
    wchar_t exe[32768]{}, system[512]{};
    const auto n = GetModuleFileNameW(nullptr, exe, 32768);
    const auto len = GetSystemDirectoryW(system, 512);
    check(n && n < 32768 && len && len < 512, "Cannot locate telemetry helper.");
    auto args = L"miqos --vendor-snapshot " + std::to_wstring(reinterpret_cast<uintptr_t>(inherited));
    auto env = environment(optimization::Loading::copy);
    STARTUPINFOEXW start{};
    start.StartupInfo.cb = sizeof(start);
    start.lpAttributeList = attrs.list;
    PROCESS_INFORMATION pi{};
    const auto begin = steady_clock::now();
    check(CreateProcessW(exe, args.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW |
        EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT, env.data(), system,
        &start.StartupInfo, &pi), "Cannot launch telemetry helper.");
    auto process = own(pi.hProcess);
    auto thread = own(pi.hThread);
    if (!AssignProcessToJobObject(job.get(), process.get()) || ResumeThread(thread.get()) == DWORD(-1)) {
        TerminateProcess(process.get(), 1);
        WaitForSingleObject(process.get(), 1000);
        return false;
    }
    SIZE_T tree_peak{}, helper_peak{};
    DWORD state{};
    do {
        state = WaitForSingleObject(process.get(), details ? 5 : 5000);
        if (state != WAIT_TIMEOUT || !details) break;
        PROCESS_MEMORY_COUNTERS child{}, parent{};
        if (K32GetProcessMemoryInfo(process.get(), &child, sizeof(child)) &&
            K32GetProcessMemoryInfo(GetCurrentProcess(), &parent, sizeof(parent))) {
            tree_peak = std::max(tree_peak, child.WorkingSetSize + parent.WorkingSetSize);
            helper_peak = std::max(helper_peak, child.PeakWorkingSetSize);
        }
    } while (steady_clock::now() - begin < seconds(5));
    if (state != WAIT_OBJECT_0) {
        TerminateJobObject(job.get(), 2);
        WaitForSingleObject(process.get(), 1000);
        return false;
    }
    DWORD code{};
    if (!GetExitCodeProcess(process.get(), &code) || code || snapshot.count != devices.size()) return false;
    if (details) {
        const auto total = duration<double,std::milli>(steady_clock::now()-begin).count();
        std::cout << "Telemetry helper_ms=" << total << " vendor_ms=" << snapshot.vendor_ms;
        std::cout << " helper_peak_ws=" << helper_peak << " sampled_tree_ws=" << tree_peak;
        std::cout << '\n';
    }
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& r = snapshot.readings[i];
        if (r.luid != devices[i]->adapter_luid || r.device != devices[i]->device_id ||
            r.ram.free_bytes > r.ram.total_bytes || r.ram.used_bytes > r.ram.total_bytes) return false;
    }
    for (size_t i = 0; i < devices.size(); ++i) {
        auto& g = *devices[i];
        const auto& r = snapshot.readings[i];
        if (r.ram.total_bytes) g.memory.nvml = r.ram;
        if (r.limit) g.telemetry.enforced_mw = r.limit;
        if (r.draw != UINT_MAX) g.telemetry.draw_mw = r.draw;
        if (r.graphics != UINT_MAX) g.telemetry.graphics_mhz = r.graphics;
        if (r.memory != UINT_MAX) g.telemetry.memory_mhz = r.memory;
        if (r.temp != UINT_MAX) g.telemetry.temperature_deci_c = r.temp;
        if (r.bandwidth) g.telemetry.max_bandwidth_bps = r.bandwidth;
        if (r.warning || !r.ram.total_bytes)
            g.memory.warnings.push_back({"NVML helper incomplete", r.domain, r.warning});
    }
    return true;
}
} // namespace

int vendor_snapshot(std::wstring_view value) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)) return 1;
    Mapping view(reinterpret_cast<HANDLE>(std::stoull(std::wstring(value))));
    auto& snapshot = *view.data;
    const auto n = snapshot.count;
    if (!n || n > std::size(snapshot.readings)) return 1;
    std::vector<GpuInfo> devices(n);
    for (Count i = 0; i < n; ++i) {
        devices[i].vendor_id = 0x10de;
        devices[i].device_id = snapshot.readings[i].device;
        devices[i].adapter_luid = snapshot.readings[i].luid;
    }
    const auto start = steady_clock::now();
    probe_nvml(devices);
    snapshot.vendor_ms = duration<double,std::milli>(steady_clock::now()-start).count();
    for (Count i = 0; i < n; ++i) {
        auto& r = snapshot.readings[i];
        const auto& t = devices[i].telemetry;
        r.limit = t.enforced_mw.value_or(0);
        r.draw = t.draw_mw.value_or(UINT_MAX);
        r.graphics = t.graphics_mhz.value_or(UINT_MAX);
        r.memory = t.memory_mhz.value_or(UINT_MAX);
        r.temp = t.temperature_deci_c.value_or(UINT_MAX);
        r.bandwidth = t.max_bandwidth_bps.value_or(0);
        r.ram = devices[i].memory.nvml.value_or(DeviceMemory{});
        if (!devices[i].memory.warnings.empty()) {
            const auto& warning = devices[i].memory.warnings.front();
            r.warning = warning.code;
            r.domain = warning.domain;
        }
    }
    return 0;
}

void parent_telemetry(GpuProfile& profile, bool details) {
    std::vector<GpuInfo*> devices;
    for (auto& gpu : profile.adapters)
        if (gpu.vendor_id == 0x10de && gpu.kind != GpuKind::integrated && gpu.physical_adapter_count.value_or(1) == 1)
            devices.push_back(&gpu);
    if (!devices.empty()) {
        bool ok = false;
        try { ok = devices.size() <= 32 && collect_vendor(devices, details); }
        catch (const std::exception&) { /* Keep Windows evidence. */ }
        if (!ok) for (auto* gpu : devices)
            gpu->memory.warnings.push_back({"Telemetry helper unavailable", MemoryErrorDomain::validation, 1});
    }
}

HardwareResult parent_snapshot(GpuProbe probe, bool details) {
    const auto start = steady_clock::now();
    auto result = detect_hardware(probe == GpuProbe::include_nvml ? GpuProbe::windows : probe);
    const auto windows = steady_clock::now();
    if (auto* hw = std::get_if<HardwareProfile>(&result); hw && probe == GpuProbe::include_nvml)
        parent_telemetry(hw->gpu, details);
    if (details) std::cout << "Discovery windows_ms=" << duration<double,std::milli>(windows-start).count()
        << " total_ms=" << duration<double,std::milli>(steady_clock::now()-start).count() << '\n';
    return result;
}

#ifndef MIQOS_HAS_LLAMA
int profile_command(int, wchar_t**) {
    throw std::runtime_error("Profile management requires the enabled adapter.");
}
#endif

int worker(std::wstring_view value) {
#ifdef MIQOS_HAS_LLAMA
    return serve(value, run_llama);
#else
    return serve(value, nullptr);
#endif
}

void validate(const Plan& p, const planning::Request& r, Count tokens) {
    const auto& k = p.key;
    const bool gpu = k.luid.has_value();
    const auto name = p.target == Target::cuda ? "llama.cpp CUDA" :
                      p.target == Target::vulkan ? "llama.cpp Vulkan" : "llama.cpp CPU";
    check(k.build == "b13361" && k.backend == name &&
        (gpu ? (p.target == Target::vulkan || p.target == Target::cuda) : p.target == Target::cpu) &&
        p.status != Support::unknown &&
        p.status != Support::unsupported && !p.integrated && k.sequences == 1 &&
        r.sequences == 1 && (p.moe ? static_placement(p).has_value() : !k.cpu_expert_layers), "No execution adapter for this plan.");
    check(k.context >= r.context && k.context <= 1048576 && tokens && tokens < k.context &&
        tokens <= 2048 && k.threads && k.layers && k.layers <= 256 && k.gpu_layers <= k.layers &&
        gpu == (k.gpu_layers > 0) && (!r.require_gpu || gpu) &&
        k.output_on_device == gpu && (gpu || !k.cache_on_device),
        "Invalid context, token count or placement.");
    const auto* pair = profile(k.cache, k.technique);
    if (p.moe) check(pair && pair->id == Cache::f16 && p.target != Target::vulkan &&
        (p.architecture == "olmoe" || p.architecture == "llama" || p.architecture == "qwen3moe" ||
         p.architecture == "qwen2moe"), "Unsupported static MoE adapter or cache.");
#ifndef MIQOS_PROBE
    check(pair && pair->id != Cache::q4, "Q4_0 key quality check failed.");
#endif
    check(pair && r.permits(pair->id) && (pair->id == Cache::f16 ||
        (p.target == Target::cpu && (pair->id == Cache::q8_f16 || pair->id == Cache::bf16)) ||
        (k.cache_on_device && p.architecture == "qwen2" &&
         ((p.target == Target::vulkan && pair->id == Cache::q8_f16) ||
          (p.target == Target::cuda && k.gpu_layers == k.layers)))),
        "Unverified cache method or missing consent.");
}

#ifdef MIQOS_HAS_LLAMA
namespace {
std::wstring local_path(HANDLE file) {
    check(GetFileType(file) == FILE_TYPE_DISK, "Expected a local disk file.");
    wchar_t path[32768]{};
    const auto n = GetFinalPathNameByHandleW(file, path, 32768, FILE_NAME_NORMALIZED);
    check(n >= 7 && n < 32768 && path[5] == L':' && GetDriveTypeW(std::wstring(path, 7).c_str()) == DRIVE_FIXED,
          "Execution requires a local fixed drive.");
    return path;
}

std::wstring read_prompt(const fs::path& path) {
    const auto absolute = fs::absolute(path);
    check(absolute.root_name().native().size() == 2 && GetDriveTypeW(absolute.root_path().c_str()) == DRIVE_FIXED,
          "Prompt must be on a local fixed drive.");
    auto file = own(CreateFileW(absolute.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    local_path(file.get());
    LARGE_INTEGER length{};
    check(GetFileSizeEx(file.get(), &length) && length.QuadPart > 0 && length.QuadPart <= prompt_limit,
          "Expected a nonempty prompt file up to 1 MiB.");
    std::string bytes(length.LowPart, '\0');
    DWORD read{};
    check(ReadFile(file.get(), bytes.data(), length.LowPart, &read, nullptr) && read == length.LowPart,
          "Cannot read the entire prompt.");
    std::string_view text(bytes);
    if (text.starts_with("\xef\xbb\xbf")) text.remove_prefix(3);
    check(!text.empty() && text.find('\0') == text.npos, "Empty or binary prompt.");
    std::wstring result(text.size(), L'\0');
    const auto count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(),
        static_cast<int>(text.size()), result.data(), static_cast<int>(result.size()));
    check(count > 0, "Prompt file must contain valid UTF-8.");
    result.resize(count);
    return result;
}
} // namespace
#endif

namespace {
fs::path package_root() {
    wchar_t exe[32768]{};
    const auto n = GetModuleFileNameW(nullptr, exe, 32768);
    check(n && n < 32768, "Cannot locate installed engine packages.");
    return fs::path(exe).parent_path().parent_path().parent_path();
}
Installation locate(const Package& p, const fs::path& root, const fs::path& override_dir = {}) {
    if (!override_dir.empty()) return inspect_package(p, override_dir);
    auto result = inspect_package(p, root / p.folder);
    if (p.target == Target::cpu && result.state != Presence::present) {
        auto alternate = inspect_package(p, root / package(Target::cuda)->folder);
        if (alternate.state == Presence::present) return alternate;
    }
    return result;
}
} // namespace

void list_engines() {
    const auto root = package_root();
    const auto registry = default_registry();
    std::cout << "Package catalog v" << Package::schema << ". File checks only. Hardware and drivers untested.\n";
#ifndef MIQOS_HAS_LLAMA
    std::cout << "Offline build. Execution disabled.\n";
#endif
    for (const auto& p : packages()) {
        const auto found = locate(p, root);
        std::cout << p.id << ' ' << p.revision << " - " << found.reason
                  << "\n  " << p.requirement << "\n  " << p.terms
                  << "\n  Download bytes=" << p.download() << " required DLL bytes=" << p.installed()
                  << "\n  Files";
        for (const auto& dll : p.modules) std::cout << ' ' << fs::path(dll.name).string();
        std::cout << "\n  Static MoE=" << p.static_moe << " mmap=" << p.mapping
                  << " pageable staging=" << p.pageable << " Flash Attention=" << p.flash;
        for (const auto& b : registry.backends) if (b.target == p.target) {
            std::cout << "\n  Declared GGUF families";
            for (const auto& arch : b.architectures)
                if (p.static_moe || arch.find("moe") == std::string::npos) std::cout << ' ' << arch;
            std::cout << "\n  Weight types";
            for (const auto& type : b.encodings) std::cout << ' ' << type;
            std::cout << "\n  KV profiles (subject to model, device and consent checks)";
            for (const auto& t : b.techniques) {
                const auto* format = profile(t.pair);
                if (!format || (format->flash && !p.flash)) continue;
                std::cout << " [" << format->label;
                if (!t.architecture.empty()) std::cout << " on " << t.architecture;
                std::cout << ']';
            }
            if (p.target == Target::cpu) std::cout << " [BF16 on verified Stories]";
            else std::cout << "\n  Full GPU offload, partial=" << b.partial;
            std::cout << "\n  Estimated overhead MiB host/local/shared "
                      << *b.host_overhead/mib << '/' << *b.device_overhead/mib << '/' << *b.shared_staging/mib;
        }
        std::cout << "\n  Evidence " << p.evidence << '\n';
    }
    std::cout << "Strata - external only. No verified comparison supplied.\n";
}

int run(const HardwareProfile& hw, const planning::Request& r, Options o, std::stop_token stop) {
#ifndef MIQOS_HAS_LLAMA
    (void)hw; (void)r; (void)o; (void)stop;
    throw std::runtime_error("Offline build. Run scripts/fetch-llama.ps1 and reconfigure.");
#else
    if (!o.prompt_file.empty()) {
        check(!o.capacity && o.prompt.empty(), "Provide exactly one prompt source.");
        o.prompt = read_prompt(o.prompt_file);
    }
    check((o.capacity || !o.prompt.empty()) && o.prompt.size() <= prompt_limit && !o.model.empty() && (!o.engine.empty() || o.automatic || o.static_moe),
          "Provide an engine directory, one model and a prompt.");
    Console console;
    auto abort = [&] { return stop.stop_requested() || InterlockedCompareExchange(&interrupted, 0, 0); };
    const auto root = o.engine.empty() ? package_root() : fs::path{};
    const auto cpu = locate(*package(Target::cpu), root, o.engine);
    const auto vk = locate(*package(Target::vulkan), root, o.engine);
    const auto cuda = locate(*package(Target::cuda), root, o.engine);
    const bool allow_vk = !r.experimental_moe && !o.static_moe && (!o.fixed_backend || o.target == Target::vulkan)
        && vk.state == Presence::present;
    const bool allow_cuda = (!o.fixed_backend || o.target == Target::cuda) && cuda.state == Presence::present;
    if (cpu.state != Presence::present && !allow_vk && !allow_cuda)
        throw std::runtime_error("No installed engine package with complete dependencies. " + cpu.reason +
                                 ". Check --engine-dir and restore the pinned package.");
#ifdef MIQOS_PROBE
    const auto inspect_start = probe::now();
#endif
    auto file = own(CreateFileW(o.model.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    const auto path = local_path(file.get());
    auto result = gguf::inspect(path);
    if (auto* error = std::get_if<gguf::Error>(&result)) throw std::runtime_error(error->message);
    Model model{"Local model", std::get<gguf::Inspection>(std::move(result)), {}, 0};
    check(!model.info.split || model.info.split->count == 1, "Split models remain planning only.");
    check((o.static_moe || r.experimental_moe) == model.info.inventory.has_value(),
          "MoE quality is unverified. Use --moe-auto to accept possible answer changes or --moe-static for manual placement. Both require MoE.");
    if (r.experimental_moe) {
        check(o.automatic && !o.static_moe && !o.capacity && !o.fixed_backend &&
              std::any_of(model.info.tensors.begin(), model.info.tensors.end(),
                          [](const auto& t) { return t.name == "output.weight"; }),
              "Automatic static MoE requires an untied output and automatic backend selection.");
    }
    if (o.static_moe) {
        check(!o.automatic && !o.capacity && o.fixed_backend &&
              (o.target == Target::cpu || (o.target == Target::cuda && r.require_gpu)) &&
              std::any_of(model.info.tensors.begin(), model.info.tensors.end(),
                          [](const auto& t) { return t.name == "output.weight"; }),
              "Static MoE requires explicit CPU or CUDA, untied output and no tuning.");
    }
    if (r.task == Task::completion && model.info.file_bytes == 19077344) {
        const auto begin = steady_clock::now();
        model.revision = digest(file.get(), abort);
        check(!model.revision.empty(), "Model verification interrupted.");
        o.model_verified_ms = duration<double,std::milli>(steady_clock::now()-begin).count();
    }
#ifdef MIQOS_PROBE
    const auto plan_start = probe::now();
#endif
    auto registry = default_registry();
    std::erase_if(registry.backends, [&](const auto& engine) {
        if (engine.target == Target::external) return true;
        const auto& found = engine.target == Target::cpu ? cpu : engine.target == Target::cuda ? cuda : vk;
        const auto& p = *package(engine.target);
        if (engine.target != Target::cpu && o.fixed_backend && o.target != engine.target) return true;
        if ((r.experimental_moe || o.static_moe) && !p.static_moe) return true;
        if (found.state == Presence::present) return false;
        if (o.details || r.require_gpu || o.fixed_backend)
            std::cerr << "Excluded " << engine.id << ". " << found.reason << ". Check the pinned package.\n";
        return true;
    });
    // No unverified cache or dynamic expert caching for MoE.
    for (auto& engine : registry.backends) {
        engine.tune_loading = o.automatic && !o.capacity && !o.loading &&
            model.info.data_offset % 32 == 0 && package(engine.target)->mapping;
        if (o.static_moe || r.experimental_moe) {
            engine.tune_batch = r.experimental_moe;
            std::erase_if(engine.techniques, [](const auto& t) { return t.pair != Cache::f16; });
            continue;
        }
        engine.tune_batch = true;
        engine.tune_flash = package(engine.target)->flash;
        if (engine.target == Target::cpu && model.revision == stories_digest)
            engine.techniques.push_back({Cache::bf16, Support::experimental, "llama"});
#ifdef MIQOS_PROBE
        // Q4 keys degenerated in 017. Retain only the isolated comparison.
        if (engine.target == Target::cuda)
            engine.techniques.push_back({Cache::q4, Support::experimental, "qwen2"});
        if (probe::number("MIQOS_Q8", 0))
            std::erase_if(engine.techniques, [](const auto& t) { return t.pair != Cache::q8_f16; });
#endif
        if (engine.target != Target::vulkan) continue;
        std::erase_if(engine.techniques, [](const auto& t) { return profile(t.pair)->flash; });
        engine.host_experts = false;
    }
    std::vector<Acceleration> proof;
    if (r.limits.gpu.cap_bytes && r.limits.ram.cap_bytes) {
        if (allow_vk) {
            proof = probe_vulkan(hw.gpu);
            std::erase_if(proof, [&](const auto& a) {
                return std::none_of(hw.gpu.adapters.begin(), hw.gpu.adapters.end(), [&](const auto& gpu) {
                    return gpu.adapter_luid == a.luid && unique_device(hw.gpu, gpu);
                });
            });
            if (proof.empty() && (o.details || r.require_gpu))
                std::cerr << "Vulkan needs a unique discrete PCI device, Vulkan 1.2 compute and 16-bit storage.\n";
        }
        if (allow_cuda) {
            const bool driver = cuda_driver_present();
            auto candidates = cuda_candidates(hw.gpu, driver);
            if (candidates.empty() && (o.details || r.require_gpu))
                std::cerr << (driver ? "CUDA needs a unique discrete NVIDIA PCI device.\n" :
                                        "CUDA system driver missing. Check the NVIDIA installation.\n");
            for (auto& a : candidates) {
                // 017 evidence is device and architecture specific. The
                // planner additionally checks geometry, context and consent.
                const auto gpu = std::find_if(hw.gpu.adapters.begin(), hw.gpu.adapters.end(),
                    [&](const auto& g) { return g.adapter_luid == a.luid; });
                if (gpu->device_id == 0x28e0 && model.info.architecture == "qwen2")
                    for (const auto& backend : registry.backends) if (backend.target == Target::cuda)
                        for (const auto& method : backend.techniques) {
                            const auto& pair = *profile(method.pair);
                            a.techniques.push_back({backend.revision, std::string(pair.method),
                                                    std::string(pair.label), "qwen2"});
                        }
                proof.push_back(std::move(a));
            }
        }
    }
    auto prepare = [&](const HardwareProfile& current, const Plan& p, const planning::Request& policy, optimization::Loading loading) {
        const auto budgets = budget_resources(current, policy.limits);
        validate(p, policy, o.tokens);
        const auto& k = p.key;
        const auto need = optimization::loading_need(p, loading);
        check(need.has_value(), "Loading mode unavailable for this backend or cache.");
        if (loading == optimization::Loading::mapped)
            check(budgets.fits(*need), "Full model mapping exceeds live memory allowances. Use copy loading.");
        else check(budgets.fits(*need), "Parent resource check failed.");
        check(loading != optimization::Loading::mapped || model.info.data_offset % 32 == 0,
              "Unaligned model data cannot be mapped.");
        check(!o.lock_limit || (loading == optimization::Loading::mapped && !o.automatic &&
              o.lock_limit <= 32 * mib), "Locking requires an explicit bounded manual mapping.");
        Launch j{};
#ifdef MIQOS_HOLDOUT
        j.direct = o.static_moe;
#endif
        j.file = file.get();
        j.policy = policy.limits;
        j.ram = budgets.ram;
        j.parent = budgets.query_process_id;
        j.need = *need;
        j.settings.loading = loading;
        j.host_commit = p.allocation.host_bytes;
        j.file_bytes = model.info.file_bytes;
        j.lock_limit = o.lock_limit;
        j.identity = identify(current, j.need);
        check(j.identity == identify(hw, j.need), "The selected adapter changed. Replan.");
        for (const auto& gpu : budgets.options) if (gpu.adapter_luid == k.luid) j.gpu = gpu;
        j.tokens = o.tokens;
        j.context = k.context;
        j.threads = k.threads;
        j.layers = k.layers;
        j.offload = k.gpu_layers + static_cast<Count>(k.output_on_device);
        j.target = p.target;
        if (p.moe) {
            check(r.experimental_moe || (o.static_moe && p.target == o.target), "Unexpected MoE target.");
            j.moe_plan = {static_cast<Count>(model.info.tensors.size()), k.cpu_expert_layers,
                          p.costs.host_weights, p.costs.device_weights};
            for (const auto& t : model.info.tensors) j.weights.push_back(moe::weight(t));
        }
        j.gpu_cache = k.cache_on_device;
        j.telemetry = o.telemetry;
        const auto& format = *profile(k.cache, k.technique);
        j.cache = format.id;
        j.settings.flash = format.flash;
#ifdef MIQOS_PROBE
        j.probe_options.flash = j.settings.flash;
        probe::configure(j.probe_options, j.target == Target::cuda);
        j.probe_options.parent_profile = inspect_start - probe::start;
        j.probe_options.inspect = plan_start - inspect_start;
        j.probe_options.planning = probe::now() - plan_start;
#endif
        const auto dir = fs::canonical(p.target == Target::cuda ? cuda.directory :
            p.target == Target::vulkan ? vk.directory : cpu.directory);
        check(dir.native().size() < std::size(j.directory) && GetDriveTypeW(dir.root_path().c_str()) == DRIVE_FIXED,
              "Expected a local engine directory.");
        std::copy(dir.native().begin(), dir.native().end(), std::begin(j.directory));
        const auto length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, o.prompt.data(),
            static_cast<int>(o.prompt.size()), nullptr, 0, nullptr, nullptr);
        check(length > 0 && static_cast<Count>(length) <= prompt_limit, "Invalid or oversized prompt.");
        j.prompt.resize(length);
        check(WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, o.prompt.data(),
            static_cast<int>(o.prompt.size()), j.prompt.data(), length, nullptr, nullptr) == length,
            "Invalid prompt encoding.");
#ifdef MIQOS_HOLDOUT
        // Re-score the delivered placement after planning for independent
        // error analysis. This diagnostic cannot affect candidate ranking.
        const auto estimate = optimization::predict(hw, p, {static_cast<Count>(j.prompt.size()), j.tokens});
        std::fprintf(stderr, "\nFORECAST interval=%.9f prompt=%.9f inputs=%u\n",
                     estimate.interval, estimate.prompt, estimate.inputs);
#endif
        check(SetFilePointerEx(j.file, {}, nullptr, FILE_BEGIN), "Cannot rewind locked model.");
        return j;
    };
    auto bounded = r;
    bounded.exact_gpu_blocks = o.gpu_blocks;
    bounded.exact_cpu_expert_blocks = o.cpu_expert_blocks;
    MEMORYSTATUSEX system{};
    system.dwLength = sizeof(system);
    check(GlobalMemoryStatusEx(&system), "Cannot establish the private commit allowance.");
    bounded.commit_limit = std::min<Bytes>(system.ullAvailPageFile, r.limits.ram.cap_bytes);
    if (o.automatic)
        return optimize(hw, bounded, o, model, file.get(), registry, proof, prepare, abort, stop);
    auto execute = [&](const HardwareProfile& current, const Plan& p, const planning::Request& policy, Bytes* reduced_cap) {
        auto j = prepare(current, p, policy, o.loading.value_or(optimization::Loading::copy));
        if (j.settings.loading == optimization::Loading::mapped)
            std::cout << "Mapping requires room for the whole file. Host bytes required before shared GPU memory = "
                      << j.need.host_bytes << ".\n";
        std::cout << explain(p, policy, o.details)
                  << "Verifying engine and resources before loading...\n" << std::flush;
        return supervise(j, stop, reduced_cap, nullptr, true);
    };
    const auto choices = recommend(hw, {&model, 1}, bounded, registry, proof);
    if (choices.plans.empty()) {
        for (const auto& reason : choices.rejected) std::cerr << reason.subject << ". " << reason.reason << '\n';
        return 1;
    }
    const auto& selected = choices.plans.front();
    Bytes reduced{};
    const int exit_code = execute(hw, selected, r, &reduced);
    if (!exit_code || !reduced || stop.stop_requested() || o.gpu_blocks || o.cpu_expert_blocks) return exit_code;
    auto retry = bounded;
    retry.limits.gpu.cap_bytes = std::min(reduced, r.limits.gpu.cap_bytes);
    retry.require_gpu = true;
    retry.context = retry.preferred_context = selected.key.context;
    retry.fixed_cache = profile(selected.key.cache, selected.key.technique)->id;
    retry.max_gpu_blocks = selected.key.gpu_layers - 1;
    auto refreshed = parent_snapshot(o.telemetry ? GpuProbe::include_nvml : GpuProbe::windows);
    const auto* current = std::get_if<HardwareProfile>(&refreshed);
    if (!current || identify(*current, selected.allocation) != identify(hw, selected.allocation)) return exit_code;
    const auto next = recommend(*current, {&model, 1}, retry, registry, proof);
    for (const auto& p : next.plans) {
        if (p.target != selected.target || p.key.luid != selected.key.luid || p.key.gpu_layers >= selected.key.gpu_layers ||
            p.key.cache != selected.key.cache || p.key.context != selected.key.context) continue;
        std::cerr << "GPU allowance fell before loading. Retrying once with fewer GPU blocks.\n";
        return execute(*current, p, retry, nullptr);
    }
    return exit_code;
#endif
}
} // namespace miqos::execution
