#include "budget.hpp"
#include "inspect_cli.hpp"
#include "recommend.hpp"
#include "execution.hpp"
#include "profiles.hpp"
#include "packages.hpp"
#include <algorithm>
#include <limits>
#include <string_view>
#include <iostream>
#include <iomanip>
#include <exception>
#include <cstdlib>
#ifdef MIQOS_PROBE
#include "session.hpp"
#include "idle.hpp"

static void idle_window(const char* phase) {
    if (miqos::execution::probe::number("MIQOS_IDLE", 0) == 1) {
        std::cerr << "\nIDLE " << phase << std::endl;
        idle_measure(phase);
    }
}
#endif

static const char* architecture_name(
    CpuArchitecture architecture
) {
    switch (architecture) {
        case CpuArchitecture::x86_64:
            return "x86-64";

        case CpuArchitecture::x86:
            return "x86";

        case CpuArchitecture::arm64:
            return "ARM64";

        case CpuArchitecture::arm:
            return "ARM";

        default:
            return "Unknown";
    }
}

static const char* feature_status(bool supported) {
    return supported ? "Supported" : "Not supported";
}

static const char* gpu_vendor_name(
    std::uint32_t vendor_id
) {
    switch (vendor_id) {
        case 0x10DE:
            return "NVIDIA";

        case 0x1002:
            return "AMD";

        case 0x8086:
            return "Intel";

        default:
            return "Unknown vendor";
    }
}

static void print_budget(const miqos::Budget& budget, miqos::MemoryLimits limits) {
    std::cout << "Headroom estimate: ";
    if (budget.headroom_bytes) {
        std::cout << *budget.headroom_bytes / miqos::mib << " MiB\n";
    } else {
        std::cout << "unknown (placement disabled)\n";
    }
    std::cout << "Cap / reserve / safety margin (MiB): "
              << limits.cap_bytes / miqos::mib << " / "
              << limits.reserve_bytes / miqos::mib << " / "
              << budget.margin_bytes / miqos::mib << '\n'
              << "Inference allowance: " << budget.allowed_bytes / miqos::mib << " MiB\n";
}

static void print_memory(const GpuInfo& gpu) {
    const auto& memory = gpu.memory;
    const auto segment = [](const char* name, const std::optional<ProcessSegment>& info) {
        std::cout << name << " OS budget / process usage (MiB): ";
        if (info) {
            std::cout << info->budget_bytes / miqos::mib << " / "
                      << info->usage_bytes / miqos::mib << '\n';
        } else {
            std::cout << "unknown\n";
        }
    };
    const auto usage = [](const char* name, const std::optional<AdapterUsage>& info) {
        std::cout << name << " adapter committed / resident (MiB): ";
        if (info) {
            std::cout << info->committed_bytes / miqos::mib << " / "
                      << info->resident_bytes / miqos::mib << '\n';
        } else {
            std::cout << "unknown\n";
        }
    };
    std::cout << "Adapter type: " << (gpu.kind == GpuKind::integrated ? "integrated (shares RAM)" :
                 gpu.kind == GpuKind::discrete ? "discrete" : "unknown") << '\n';
    if (gpu.physical_adapter_count != 1u) {
        std::cout << "Node 0 only, linked or unknown node count\n";
    }
    segment("Local", memory.local);
    segment("Non-local", memory.non_local);
    usage("Dedicated", memory.dedicated);
    usage("Shared", memory.shared);
    if (memory.nvml) {
        const auto& device = *memory.nvml;
        std::cout << "NVML physical VRAM total / used (including reserved) / free (MiB): "
                  << device.total_bytes / miqos::mib << " / "
                  << device.used_bytes / miqos::mib << " / "
                  << device.free_bytes / miqos::mib << '\n';
    } else {
        std::cout << "Physical VRAM: unverified\n";
    }
    for (const auto& warning : memory.warnings) {
        const char* domain = "validation";
        switch (warning.domain) {
            case MemoryErrorDomain::hresult: domain = "HRESULT"; break;
            case MemoryErrorDomain::ntstatus: domain = "NTSTATUS"; break;
            case MemoryErrorDomain::win32: domain = "Win32"; break;
            case MemoryErrorDomain::nvml: domain = "NVML"; break;
            case MemoryErrorDomain::validation: break;
        }
        std::cout << "Memory warning: " << warning.operation << " (" << domain
                  << " 0x" << std::hex << warning.code << std::dec << ")\n";
    }
}

static const char* platform_name(Platform p) {
    return p == Platform::mobile ? "mobile" : p == Platform::desktop ? "desktop" : "unknown";
}
static std::string reading(auto value) { return value ? std::to_string(*value) : "unknown"; }

static void print_gpus(const GpuProfile& profile, const miqos::Resources& resources,
                       miqos::MemoryLimits limits) {
    constexpr double gib = 1024.0 * 1024 * 1024;

    std::cout << "\n--- GRAPHICS ---\n";

    std::cout << "Detected adapters: "
              << profile.adapters.size() << '\n';

    std::cout << "Discovery: "
              << (profile.discovery_complete
                    ? "Complete"
                    : "Incomplete")
              << '\n';

    std::cout << "Each adapter is a separate option. Shared allocations also consume RAM.\n"
                 "OS budgets apply to this process. A separate engine must recheck its own.\n";
    for (std::size_t i = 0; i < profile.adapters.size(); ++i) {
        const auto& gpu = profile.adapters[i];
        std::cout << "\nGPU model: "
                  << gpu.model << '\n';
        const auto& t = gpu.telemetry;
        std::cout << "GPU deployment (host inference): " << platform_name(gpu.deployment)
                  << "\nPCI address: " << (gpu.pci_address.empty() ? "unknown" : gpu.pci_address)
                  << "\nEnforced limit / draw (mW): " << reading(t.enforced_mw) << " / " << reading(t.draw_mw)
                  << "\nGraphics / memory (MHz): " << reading(t.graphics_mhz) << " / " << reading(t.memory_mhz)
                  << "\nMax memory bandwidth (bytes/s): " << reading(t.max_bandwidth_bps)
                  << "\nTemperature (tenths C): " << reading(t.temperature_deci_c) << '\n';

        std::cout << "Vendor: "
                  << gpu_vendor_name(gpu.vendor_id)
                  << '\n';

        std::cout << "Vendor ID: 0x"
                  << std::hex << gpu.vendor_id
                  << std::dec << '\n';

        std::cout << "Device ID: 0x"
                  << std::hex << gpu.device_id
                  << std::dec << '\n';

        std::cout << "Adapter LUID: 0x"
                  << std::hex << gpu.adapter_luid
                  << std::dec << '\n';

        std::cout << std::fixed << std::setprecision(2);

        std::cout << "DXGI dedicated video capacity: "
                  << gpu.dedicated_video_bytes / gib
                  << " GiB\n";

        std::cout << "Dedicated system memory: "
                  << gpu.dedicated_system_bytes / gib
                  << " GiB\n";

        std::cout << "Shared system memory limit: "
                  << gpu.shared_system_bytes / gib
                  << " GiB\n";
        print_memory(gpu);
        print_budget(resources.options[i].memory, limits);
        if (gpu.kind == GpuKind::discrete) {
            std::cout << "Non-local subset of GPU allowance (also uses RAM): "
                      << resources.options[i].non_local_limit_bytes / miqos::mib << " MiB\n";
        }
        if (gpu.kind == GpuKind::integrated) {
            std::cout << "Combined host + GPU limit: "
                      << resources.options[i].host_limit_bytes / miqos::mib << " MiB\n";
        }
    }

    for (const auto& error : profile.errors) {
        std::cerr << "GPU warning: "
                  << error.message;

        if (error.error_code != 0) {
            std::cerr << " (HRESULT: 0x"
                      << std::hex << error.error_code
                      << std::dec << ')';
        }

        std::cerr << '\n';
    }
}

static void print_hardware(const HardwareProfile& profile) {
    constexpr double gib = 1024.0 * 1024 * 1024;

    const auto& ram = profile.ram;
    const auto& cpu = profile.cpu;

    std::cout << "\n--- MEMORY ---\n";

    std::cout << std::fixed << std::setprecision(2);

    std::cout << "Total RAM: "
              << ram.total_bytes / gib << " GiB\n";

    std::cout << "Available RAM: "
              << ram.available_bytes / gib << " GiB\n";

    std::cout << "RAM utilization: "
              << ram.utilization_percent << "%\n";

    std::cout << "\n--- PROCESSOR ---\n";

    std::cout << "CPU model: "
              << cpu.model << '\n';
    std::cout << "Platform: " << platform_name(profile.platform)
              << "\nPower source: " << (!profile.ac_power ? "unknown" : *profile.ac_power ? "AC" : "battery")
              << "\nWindows CPU max / current / limit (MHz): " << reading(cpu.max_mhz)
              << " / " << reading(cpu.current_mhz) << " / " << reading(cpu.limit_mhz) << '\n';

    std::cout << "CPU architecture: "
              << architecture_name(cpu.architecture) << '\n';

    std::cout << "Logical processors: "
              << cpu.logical_processors << '\n';

    std::cout << "Physical cores: "
              << cpu.physical_cores << '\n';

    if (cpu.core_classes.size() == 1) {
        std::cout << "CPU core classes: 1 reported\n";
    }
    else if (cpu.core_classes.size() > 1) {
        std::cout << "Heterogeneous CPU topology detected\n";

        const auto lowest_class =
            cpu.core_classes.begin()->first;

        const auto highest_class =
            cpu.core_classes.rbegin()->first;

        for (const auto& entry : cpu.core_classes) {
            std::cout << "Core class "
                      << entry.first << ": "
                      << entry.second << " cores";

            if (entry.first == highest_class) {
                std::cout << " (Higher performance)";
            }
            else if (entry.first == lowest_class) {
                std::cout << " (Higher efficiency)";
            }

            std::cout << '\n';
        }
    }

    std::cout << "\n--- CPU FEATURES ---\n";

    std::cout << "SSE4.2: "
              << feature_status(cpu.features.sse42) << '\n';

    std::cout << "AVX: "
              << feature_status(cpu.features.avx) << '\n';

    std::cout << "AVX2: "
              << feature_status(cpu.features.avx2) << '\n';

    std::cout << "FMA: "
              << feature_status(cpu.features.fma) << '\n';

    std::cout << "AVX-512F: "
              << feature_status(cpu.features.avx512f) << '\n';
}

static void usage() {
    std::cout << "miqos profiles list|show ID|remove ID --yes|clear --yes [--history DIR]\n"
                 "miqos run --profile-check ... | --optimize deep --recalibrate ...\n"
                 "miqos engines (package inventory without loading engines)\n"
                 "miqos inspect <file.gguf> | inspect --shards <ordered files...>\n"
                 "miqos run --prompt TEXT --ram-mib N [--gpu-mib N] [options] <file.gguf>\n"
                 "      Use --prompt-file PATH instead of --prompt for local UTF-8 text up to 1 MiB.\n"
                 "miqos run --capacity --ram-mib N [--gpu-mib N] [options] <file.gguf> (estimate only)\n"
                 "      --optimize instant|quick|deep [--seconds N] [--history DIR | --no-history]\n"
                 "      --objective balanced|generation|prefill|first|latency|context|efficiency|responsive\n"
                 "      --requests N  Expected identical cold requests including this one (1 to 1000000)\n"
                 "      --force-calibration  Deep only, waive payback check within the time budget\n"
                 "      Instant is the default. Quick and Deep may repeat the prompt locally before answering.\n"
                 "      --memory copy|mmap|pageable (fixed backend experiments) [--lock-mib 1..32 with mmap only]\n"
                 "      --moe-auto (experimental automatic static placement, answers may change)\n"
                 "      --moe-static --backend cpu|cuda [--gpu-blocks N] [--cpu-expert-blocks N] (experimental)\n"
                 "      --engine-dir DIR [--backend cpu|vulkan|cuda] [--tokens N] [planning options]\n"
                 "      Raw completion, one conversation. Task completion is for the verified Stories fixture.\n"
                 "miqos recommend [--shards] [options] <file.gguf> [more files...]\n"
                 "      --task chat|math|code|summary --priority balanced|quality|speed\n"
                 "      --context N [--prefer-context N] [--sequences N] [--reserve-cores N]\n"
                 "      [--kv f16|auto|bf16|q8-f16|q8|q8-q4] (non-f16 opts into experimental cache, possible quality loss)\n"
                 "      [--min-bits N] [--advanced] [--validated-only] [--require-gpu] [--details]\n"
                 "      Defaults are chat, balanced, 2048 tokens and one sequence.\n"
                 "      Set a RAM cap to plan. A GPU cap also probes Vulkan.\n"
                 "miqos [--ram-mib N] [--gpu-mib N] [--reserve-ram-mib N] "
                 "[--reserve-gpu-mib N]\n"
                 "      [--mode responsive|balanced|throughput] [--live] [--nvml]\n"
                 "Caps and extra reserves default to zero. Default mode is balanced.\n"
                 "GPU cap applies to one adapter at a time. A nonzero GPU cap or --live\n"
                 "requests OS budgets. --nvml adds NVIDIA readings. Both can wake GPUs.\n";
}

namespace planning = miqos::planning;
struct Command {
    bool recommend = false, details = false, shards = false;
    bool run = false;
    miqos::execution::Options execution;
    GpuProbe probe = GpuProbe::passive;
    planning::Request request;
    std::vector<const wchar_t*> files;
};

static bool parse_options(int argc, wchar_t** argv, Command& command) {
    namespace opt = miqos::optimization;
    auto& run = command.execution;
    bool mode_set{}, goal_set{}, requests_set{};
    auto& probe = command.probe;
    auto& request = command.request;
    auto& policy = request.limits;
    for (int i = command.recommend ? 2 : 1; i < argc; ++i) {
        const std::wstring_view option = argv[i];
        if (option == L"--details") { command.details = true; continue; }
        if (command.recommend) {
            if (!option.starts_with(L"--")) { command.files.push_back(argv[i]); continue; }
            if (!command.run && option == L"--shards") { command.shards = true; continue; }
            if (option == L"--advanced") { request.advanced = true; continue; }
            if (option == L"--validated-only") { request.validated_only = true; continue; }
            if (option == L"--require-gpu") { request.require_gpu = true; continue; }
#ifndef MIQOS_PROBE
            if (command.run && option == L"--moe-auto" && !request.experimental_moe) {
                request.experimental_moe = true;
                continue;
            }
#endif
            if (command.run && option == L"--moe-static" && !run.static_moe) { run.static_moe = true; continue; }
            if (command.run && option == L"--capacity") { run.capacity = true; continue; }
            if (command.run && option == L"--profile-check") { run.profile_check = true; continue; }
            if (command.run && option == L"--recalibrate") { run.recalibrate = true; continue; }
            if (command.run && option == L"--no-history") { run.persist = false; continue; }
            if (command.run && option == L"--force-calibration" && !run.optimization.force_calibration) {
                run.optimization.force_calibration = true;
                continue;
            }
        }
        if (option == L"--live") {
            if (probe == GpuProbe::passive) probe = GpuProbe::windows;
            continue;
        }
        if (option == L"--nvml") {
            probe = GpuProbe::include_nvml;
            continue;
        }
        if (++i == argc) return false;
        const std::wstring_view value = argv[i];
        if (command.recommend && option == L"--kv") {
            if (request.fixed_cache || request.auto_cache) return false;
            if (value == L"auto") request.auto_cache = true;
            else {
                for (const auto& p : planning::profiles) if (p.option == value) request.fixed_cache = p.id;
                if (!request.fixed_cache) return false;
#ifndef MIQOS_PROBE
                if (*request.fixed_cache == planning::Cache::q4) {
                    std::cerr << "Q4_0 keys failed retrieval and generation checks. Available only in the test probe.\n";
                    return false;
                }
#endif
            }
            continue;
        }
        if (command.run && option == L"--memory" && !run.loading) {
            if (value == L"copy") run.loading = opt::Loading::copy;
            else if (value == L"mmap") run.loading = opt::Loading::mapped;
            else if (value == L"pageable") run.loading = opt::Loading::pageable;
            else return false;
            continue;
        }
        if (command.run && option == L"--recalibrate-id" && !run.recalibrate) {
            if (value.size() != 80 || value.find_first_not_of(L"0123456789abcdef") != value.npos) return false;
            for (auto ch : value) run.recalibrate_id.push_back(static_cast<char>(ch));
            run.recalibrate = true;
            continue;
        }
        if (command.run && option == L"--history" && !value.empty()) { run.history = value; continue; }
        if (command.run && option == L"--optimize" && !mode_set) {
            mode_set = true;
            if (value == L"instant") run.optimization.mode = opt::Mode::instant;
            else if (value == L"quick") run.optimization.mode = opt::Mode::quick;
            else if (value == L"deep") run.optimization.mode = opt::Mode::deep;
            else return false;
            continue;
        }
        if (command.run && option == L"--objective" && !goal_set) {
            goal_set = true;
            auto& goal = run.optimization.goal;
            if (value == L"balanced") goal = opt::Goal::balanced;
            else if (value == L"generation") goal = opt::Goal::generation;
            else if (value == L"prefill") goal = opt::Goal::prefill;
            else if (value == L"first") goal = opt::Goal::first;
            else if (value == L"latency") goal = opt::Goal::latency;
            else if (value == L"context") goal = opt::Goal::context;
            else if (value == L"efficiency") goal = opt::Goal::efficiency;
            else if (value == L"responsive") goal = opt::Goal::responsive;
            else return false;
            continue;
        }
        if (command.run && option == L"--backend") {
            if (run.fixed_backend) return false;
            run.fixed_backend = true;
            if (value == L"cpu") command.execution.target = planning::Target::cpu;
            else if (value == L"vulkan") command.execution.target = planning::Target::vulkan;
            else if (value == L"cuda") command.execution.target = planning::Target::cuda;
            else return false;
            continue;
        }
        if (command.run && option == L"--engine-dir") { command.execution.engine = value; continue; }
        if (command.run && (option == L"--prompt" || option == L"--prompt-file")) {
            if (!run.prompt.empty() || !run.prompt_file.empty() || value.empty()) return false;
            if (option == L"--prompt") run.prompt = value;
            else run.prompt_file = value;
            continue;
        }
        if (command.recommend && option == L"--task") {
            if (value == L"math") request.task = planning::Task::math;
            else if (command.run && value == L"completion") request.task = planning::Task::completion;
            else if (value == L"chat") request.task = planning::Task::chat;
            else if (value == L"code") request.task = planning::Task::code;
            else if (value == L"summary") request.task = planning::Task::summary;
            else return false;
            continue;
        }
        if (command.recommend && option == L"--priority") {
            if (value == L"quality") request.priority = planning::Priority::quality;
            else if (value == L"balanced") request.priority = planning::Priority::balanced;
            else if (value == L"speed") request.priority = planning::Priority::speed;
            else return false;
            continue;
        }
        if (option == L"--mode") {
            if (value == L"responsive") policy.responsiveness = miqos::Responsiveness::responsive;
            else if (value == L"balanced") policy.responsiveness = miqos::Responsiveness::balanced;
            else if (value == L"throughput") policy.responsiveness = miqos::Responsiveness::throughput;
            else return false;
            continue;
        }
        std::uint64_t amount = 0;
        constexpr auto max_mib = std::numeric_limits<std::uint64_t>::max() / miqos::mib;
        if (value.empty()) return false;
        for (const auto c : value) {
            if (c < L'0' || c > L'9') return false;
            const auto digit = static_cast<unsigned>(c - L'0');
            if (amount > (max_mib - digit) / 10) return false;
            amount = amount * 10 + digit;
        }
        if (command.recommend && amount <= std::numeric_limits<planning::Count>::max()) {
            const auto count = static_cast<planning::Count>(amount);
            if (command.run && option == L"--requests" && count && count <= 1000000 && !requests_set) {
                requests_set = true;
                run.optimization.requests = count;
                continue;
            }
            if (command.run && option == L"--lock-mib" && count && count <= 32 && !run.lock_limit) {
                run.lock_limit = amount * miqos::mib;
                continue;
            }
            if (command.run && option == L"--seconds" && count && count <= 3600 && !run.optimization.seconds) {
                run.optimization.seconds = count; continue;
            }
            if (command.run && option == L"--gpu-blocks" && !run.gpu_blocks && count <= 256) {
                run.gpu_blocks = count;
                continue;
            }
            if (command.run && option == L"--cpu-expert-blocks" && !run.cpu_expert_blocks && count <= 256) {
                run.cpu_expert_blocks = count;
                continue;
            }
            if (command.run && option == L"--tokens") { command.execution.tokens = count; continue; }
            if (option == L"--context") { request.context = count; continue; }
            if (option == L"--prefer-context") { request.preferred_context = count; continue; }
            if (option == L"--sequences") { request.sequences = count; continue; }
            if (option == L"--reserve-cores") { request.reserve_cores = count; continue; }
            if (option == L"--min-bits") { request.min_weight_bits = count; continue; }
        }
        amount *= miqos::mib;
        if (option == L"--ram-mib") policy.ram.cap_bytes = amount;
        else if (option == L"--gpu-mib") policy.gpu.cap_bytes = amount;
        else if (option == L"--reserve-ram-mib") policy.ram.reserve_bytes = amount;
        else if (option == L"--reserve-gpu-mib") policy.gpu.reserve_bytes = amount;
        else return false;
    }
    if (command.run) {
#ifndef MIQOS_PROBE
        if (run.capacity) {
            if (mode_set || goal_set || requests_set || !run.prompt.empty() || !run.prompt_file.empty() || !run.history.empty()) return false;
            run.optimization.goal = opt::Goal::context;
        }
        run.automatic = run.capacity || mode_set || goal_set || requests_set || !run.fixed_backend || run.engine.empty();
#else
        if (run.capacity || mode_set || goal_set || requests_set) return false;
        run.fixed_backend = true;
#endif
        if (run.recalibrate || run.profile_check) {
            if (!run.automatic || run.static_moe || !run.persist || run.capacity ||
                (run.recalibrate && (run.profile_check || run.optimization.mode != opt::Mode::deep))) return false;
            if (run.recalibrate) run.optimization.force_calibration = true;
        }
        if (request.experimental_moe && (!run.automatic || run.static_moe || run.capacity ||
            run.fixed_backend || request.advanced || request.auto_cache ||
            (request.fixed_cache && request.fixed_cache != planning::Cache::f16))) return false;
        if (run.static_moe) {
            if (!run.fixed_backend || run.target == planning::Target::vulkan || run.capacity ||
                mode_set || goal_set || requests_set || !run.history.empty() || run.optimization.seconds ||
                run.optimization.force_calibration || request.auto_cache || request.advanced ||
                (request.fixed_cache && request.fixed_cache != planning::Cache::f16)) return false;
            run.automatic = false;
            if (run.target == planning::Target::cuda) request.require_gpu = true;
        } else if (run.gpu_blocks || run.cpu_expert_blocks) return false;
        if (run.lock_limit && run.loading != opt::Loading::mapped) return false;
        if (run.loading && *run.loading != opt::Loading::copy &&
            (run.automatic || !run.fixed_backend || run.target == planning::Target::vulkan ||
             (run.loading == opt::Loading::pageable && run.target != planning::Target::cuda))) return false;
        if (!goal_set && request.priority == planning::Priority::speed) run.optimization.goal = opt::Goal::generation;
        if (run.optimization.goal == opt::Goal::responsive) {
            if (policy.responsiveness == miqos::Responsiveness::throughput) return false;
            policy.responsiveness = miqos::Responsiveness::responsive;
        }
        return command.files.size() == 1 && (run.automatic || run.static_moe || !run.engine.empty()) &&
            (run.capacity || !run.prompt.empty() || !run.prompt_file.empty()) && run.tokens && run.tokens <= 2048 && (run.persist || run.history.empty()) &&
            (!run.optimization.seconds || run.optimization.mode != opt::Mode::instant) &&
            (run.optimization.requests == 1 || run.persist) &&
            (!run.optimization.force_calibration || (run.optimization.mode == opt::Mode::deep && run.persist)) &&
            (!goal_set || run.optimization.goal != opt::Goal::generation || run.tokens > 1);
    }
    return !command.recommend || (!command.files.empty() && command.files.size() <= 32);
}

static int show_recommendations(const Command& command, const HardwareProfile& hardware) {
    std::vector<planning::Model> models;
    std::size_t tensor_count = 0;
    std::vector<std::filesystem::path> shards;
    if (command.shards) shards.assign(command.files.begin(), command.files.end());
    for (std::size_t index = 0; index < (command.shards ? 1 : command.files.size()); ++index) {
        const auto* file = command.files[index];
        auto result = command.shards ? miqos::gguf::inspect_shards(shards) : miqos::gguf::inspect(file);
        if (const auto* err = std::get_if<miqos::gguf::Error>(&result)) {
            std::cerr << "Skipped input " << (index + 1) << ". " << err->message << '\n';
            continue;
        }
        auto& info = std::get<miqos::gguf::Inspection>(result);
        tensor_count += info.tensors.size();
        if (tensor_count > 100000) {
            std::cerr << "The combined inventory exceeds 100,000 tensors. Compare fewer files at a time.\n";
            return EXIT_FAILURE;
        }
        std::string id = info.name.empty() ? "Unnamed model" : info.name;
        id += " [input " + std::to_string(index + 1) + "]";
        models.push_back({std::move(id), std::move(info), {}, 0});
    }
    if (models.empty()) return EXIT_FAILURE;
    std::vector<planning::Acceleration> acceleration;
    const auto budgets = miqos::budget_resources(hardware, command.request.limits);
    if (hardware.gpu.discovery_complete && budgets.ram.allowed_bytes &&
        std::any_of(budgets.options.begin(), budgets.options.end(),
                    [](const auto& gpu) { return gpu.memory.allowed_bytes > 0; })) {
        acceleration = planning::probe_vulkan(hardware.gpu);
        for (auto& a : planning::cuda_candidates(hardware.gpu, planning::cuda_driver_present()))
            acceleration.push_back(std::move(a));
    }
    const auto report = planning::recommend(hardware, models, command.request,
                                            planning::default_registry(), acceleration);
    if (report.plans.empty()) {
        std::cout << "No eligible plan meets your requirements.\n";
    } else {
        std::cout << "Recommended starting point\n";
        const auto limit = command.details ? report.plans.size() : 1;
        for (std::size_t i = 0; i < limit; ++i) {
            if (i) std::cout << "\nAlternative\n";
            std::cout << planning::explain(report.plans[i], command.request, command.details);
        }
    }
    if (command.details || report.plans.empty()) {
        std::cout << "Remaining allowances after reserves (MiB)\n  RAM "
                  << budgets.ram.allowed_bytes / miqos::mib << '\n';
        if (command.request.limits.gpu.cap_bytes) {
            for (const auto& gpu : budgets.options) {
                std::cout << "  GPU 0x" << std::hex << gpu.adapter_luid << std::dec
                          << " " << gpu.memory.allowed_bytes / miqos::mib
                          << ", combined host limit " << gpu.host_limit_bytes / miqos::mib << '\n';
            }
        }
        std::cout << "\n" << report.feasible << " feasible estimates from " << report.evaluated
                  << " placements checked.\n";
        for (const auto& rejected : report.rejected) {
            std::cout << (rejected.status == planning::Support::unsupported ? "Unsupported " : "Excluded ")
                      << rejected.subject << ". " << rejected.reason << '\n';
        }
    }
    return std::cout.flush() && !report.plans.empty() ? EXIT_SUCCESS : EXIT_FAILURE;
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc >= 2 && std::wstring_view(argv[1]) == L"profiles")
            return miqos::execution::profile_command(argc, argv);
        if (argc == 3 && std::wstring_view(argv[1]) == L"--vendor-snapshot")
            return miqos::execution::vendor_snapshot(argv[2]);
        if (argc == 2 && std::wstring_view(argv[1]) == L"engines") {
            miqos::execution::list_engines();
            return EXIT_SUCCESS;
        }
        if (argc == 3 && std::wstring_view(argv[1]) == L"--worker") return miqos::execution::worker(argv[2]);
        if (argc > 1 && std::wstring_view(argv[1]) == L"inspect") {
            if (argc == 3) return inspect_file(miqos::gguf::inspect(argv[2]));
            if (argc >= 5 && argc <= 35 && std::wstring_view(argv[2]) == L"--shards")
                return inspect_file(miqos::gguf::inspect_shards(
                    std::vector<std::filesystem::path>(argv + 3, argv + argc)));
            usage();
            return EXIT_FAILURE;
        }
        Command command;
        command.run = argc > 1 && std::wstring_view(argv[1]) == L"run";
        command.recommend = command.run || (argc > 1 && std::wstring_view(argv[1]) == L"recommend");
        if (!command.recommend) std::cout << "miqos - Hardware Profiler\n\n";
        auto& policy = command.request.limits;
        auto& probe = command.probe;
        if (argc == 2 && std::wstring_view(argv[1]) == L"--help") {
            usage();
            return EXIT_SUCCESS;
        }
        if (!parse_options(argc, argv, command)) {
            std::cerr << "Invalid options. Use whole non-negative numbers and 1-32 files for recommendations.\n";
            usage();
            return EXIT_FAILURE;
        }
        if (probe == GpuProbe::passive && policy.gpu.cap_bytes > 0) {
            probe = GpuProbe::windows;
        }
        if (!command.recommend && probe == GpuProbe::passive) {
            std::cout << "OS GPU budgets skipped. Use --live to query them.\n";
        }
#ifdef MIQOS_PROBE
        if (command.run) idle_window("empty");
#endif
        const HardwareResult result = miqos::execution::parent_snapshot(probe, command.details);

        if (const auto* error =
                std::get_if<HardwareError>(&result)) {

            std::cerr << "Hardware detection failed: "
                      << error->message << '\n';

            if (error->system_error != 0) {
                std::cerr << "Windows error code: "
                          << error->system_error << '\n';
            }

            return EXIT_FAILURE;
        }

        const auto& profile =
            std::get<HardwareProfile>(result);

        if (command.run) {
            command.execution.model = command.files.front();
            command.execution.telemetry = command.probe == GpuProbe::include_nvml;
            command.execution.details = command.details;
            const auto status = miqos::execution::run(profile, command.request, std::move(command.execution));
#ifdef MIQOS_PROBE
            if (!status) idle_window("unloaded");
#endif
            return status;
        }
        if (command.recommend) return show_recommendations(command, profile);
        const auto resources = miqos::budget_resources(profile, policy);
        print_hardware(profile);
        std::cout << "\n--- RAM BUDGET ---\n";
        print_budget(resources.ram, policy.ram);
        print_gpus(profile.gpu, resources, policy.gpu);
        std::cout << "\nSnapshot only. Zero caps disable use. See --help for options.\n";
        if (!std::cout.flush()) {
            std::cerr << "Failed to write hardware report\n";
            return EXIT_FAILURE;
        }

        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) {
        std::cerr << "Unexpected error: "
                  << error.what() << '\n';

        return EXIT_FAILURE;
    }
}
