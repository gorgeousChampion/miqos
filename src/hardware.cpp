
#include "hardware.hpp"

#include <windows.h>
#include <powrprof.h>
#include <intrin.h>
#include <vector>
#include <optional>
#include <cstring>
#include <cstddef>

// RAM detection
static std::optional<HardwareError> detect_ram(RamInfo& ram) {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);

    if (!GlobalMemoryStatusEx(&memory)) {
        const DWORD error = GetLastError();

        return HardwareError{
            "Failed to retrieve RAM information",
            error
        };
    }

    ram.total_bytes = memory.ullTotalPhys;
    ram.available_bytes = memory.ullAvailPhys;
    ram.utilization_percent = memory.dwMemoryLoad;

    return std::nullopt;
}

// CPU model detection
static std::string get_cpu_model() {
    int registers[4]{};

    __cpuid(registers, static_cast<int>(0x80000000u));

    const auto max_leaf =
        static_cast<unsigned int>(registers[0]);

    if (max_leaf < 0x80000004u) {
        return "Unknown CPU";
    }

    char brand[49]{};

    for (int i = 0; i < 3; i++) {
        __cpuid(
            registers,
            static_cast<int>(
                0x80000002u + static_cast<unsigned int>(i)
            )
        );

        std::memcpy(
            brand + i * 16,
            registers,
            16
        );
    }

    std::string model(brand);

    const auto first = model.find_first_not_of(' ');
    const auto last = model.find_last_not_of(' ');

    if (first == std::string::npos) {
        return "Unknown CPU";
    }

    return model.substr(first, last - first + 1);
}

// CPU architecture detection
static CpuArchitecture get_cpu_architecture(WORD architecture) {
    switch (architecture) {
        case PROCESSOR_ARCHITECTURE_AMD64:
            return CpuArchitecture::x86_64;

        case PROCESSOR_ARCHITECTURE_INTEL:
            return CpuArchitecture::x86;

        case PROCESSOR_ARCHITECTURE_ARM64:
            return CpuArchitecture::arm64;

        case PROCESSOR_ARCHITECTURE_ARM:
            return CpuArchitecture::arm;

        default:
            return CpuArchitecture::unknown;
    }
}

// Physical core and heterogeneous topology detection
static std::optional<HardwareError> detect_cpu_topology(
    CpuInfo& cpu
) {
    DWORD buffer_size = 0;

    const BOOL result = GetLogicalProcessorInformationEx(
        RelationProcessorCore,
        nullptr,
        &buffer_size
    );

    if (result) {
        return HardwareError{
            "Unexpected CPU topology API response",
            0
        };
    }

    const DWORD initial_error = GetLastError();

    if (initial_error != ERROR_INSUFFICIENT_BUFFER ||
        buffer_size == 0) {

        return HardwareError{
            "Failed to determine CPU topology buffer size",
            initial_error
        };
    }

    std::vector<unsigned char> buffer(buffer_size);

    bool retrieved = false;

    constexpr int max_attempts = 3;

    for (int attempt = 0; attempt < max_attempts; attempt++) {
        DWORD returned_size =
            static_cast<DWORD>(buffer.size());

        const BOOL success = GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
            >(buffer.data()),
            &returned_size
        );

        if (success) {
            if (returned_size == 0 ||
                returned_size > buffer.size()) {

                return HardwareError{
                    "Invalid CPU topology buffer size",
                    0
                };
            }

            buffer_size = returned_size;
            retrieved = true;
            break;
        }

        const DWORD error = GetLastError();

        if (error != ERROR_INSUFFICIENT_BUFFER ||
            returned_size <= buffer.size()) {

            return HardwareError{
                "Failed to retrieve CPU topology",
                error
            };
        }

        if (attempt + 1 < max_attempts) {
            buffer.resize(returned_size);
        }
    }

    if (!retrieved) {
        return HardwareError{
            "CPU topology retrieval exceeded retry limit",
            ERROR_INSUFFICIENT_BUFFER
        };
    }

    constexpr std::size_t processor_offset =
        offsetof(
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
            Processor
        );

    constexpr std::size_t minimum_record_size =
        processor_offset +
        offsetof(PROCESSOR_RELATIONSHIP, GroupMask) +
        sizeof(GROUP_AFFINITY);

    std::size_t offset = 0;

    while (offset < buffer_size) {
        const std::size_t remaining = buffer_size - offset;

        if (remaining < processor_offset) {
            return HardwareError{
                "Truncated CPU topology record",
                0
            };
        }

        const auto* record = buffer.data() + offset;

        DWORD record_size = 0;
        LOGICAL_PROCESSOR_RELATIONSHIP relationship{};

        std::memcpy(
            &record_size,
            record + offsetof(
                SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                Size
            ),
            sizeof(record_size)
        );

        std::memcpy(
            &relationship,
            record + offsetof(
                SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                Relationship
            ),
            sizeof(relationship)
        );

        if (record_size < minimum_record_size ||
            record_size > remaining) {

            return HardwareError{
                "Invalid CPU topology record size",
                0
            };
        }

        if (relationship != RelationProcessorCore) {
            return HardwareError{
                "Unexpected CPU topology relationship",
                0
            };
        }

        const auto* processor = record + processor_offset;

        WORD group_count = 0;
        BYTE efficiency_class = 0;

        std::memcpy(
            &group_count,
            processor + offsetof(
                PROCESSOR_RELATIONSHIP,
                GroupCount
            ),
            sizeof(group_count)
        );

        std::memcpy(
            &efficiency_class,
            processor + offsetof(
                PROCESSOR_RELATIONSHIP,
                EfficiencyClass
            ),
            sizeof(efficiency_class)
        );

        if (group_count != 1) {
            return HardwareError{
                "Invalid processor core group count",
                0
            };
        }

        cpu.physical_cores++;
        cpu.core_classes[efficiency_class]++;
        GROUP_AFFINITY group{};
        std::memcpy(&group, processor + offsetof(PROCESSOR_RELATIONSHIP, GroupMask), sizeof(group));
        if (!group.Group && group.Mask)
            cpu.core_masks[efficiency_class] |= group.Mask & (~group.Mask + 1);

        offset += record_size;
    }

    if (GetActiveProcessorGroupCount() != 1) cpu.core_masks.clear();
    if (cpu.physical_cores == 0) {
        return HardwareError{
            "No physical CPU cores detected",
            0
        };
    }

    return std::nullopt;
}

// CPU instruction-set detection
static std::optional<HardwareError> detect_cpu_features(
    CpuFeatures& features
) {
    int registers[4]{};

    __cpuid(registers, 0);

    const int max_leaf = registers[0];

    if (max_leaf < 1) {
        return HardwareError{
            "CPU feature information unavailable",
            0
        };
    }

    __cpuid(registers, 1);

    features.sse42 =
        (registers[2] & (1u << 20)) != 0;

    const bool osxsave =
        (registers[2] & (1u << 27)) != 0;

    const bool avx_hardware =
        (registers[2] & (1u << 28)) != 0;

    const bool fma_hardware =
        (registers[2] & (1u << 12)) != 0;

    unsigned long long xcr0 = 0;

    if (osxsave) {
        xcr0 = _xgetbv(0);
    }

    const bool avx_os =
        (xcr0 & 0x6) == 0x6;

    features.avx = avx_hardware && avx_os;
    features.fma = fma_hardware && features.avx;

    features.avx2 = false;
    features.avx512f = false;

    if (max_leaf >= 7) {
        __cpuidex(registers, 7, 0);

        features.avx2 =
            features.avx &&
            (registers[1] & (1u << 5)) != 0;

        const bool avx512_os =
            (xcr0 & 0xE6) == 0xE6;

        features.avx512f =
            features.avx &&
            avx512_os &&
            (registers[1] & (1u << 16)) != 0;
    }

    return std::nullopt;
}

// Complete CPU detection
static std::optional<HardwareError> detect_cpu(CpuInfo& cpu) {
    SYSTEM_INFO system_info{};

    GetNativeSystemInfo(&system_info);

    cpu.architecture = get_cpu_architecture(
        system_info.wProcessorArchitecture
    );

    if (cpu.architecture != CpuArchitecture::x86_64 &&
        cpu.architecture != CpuArchitecture::x86) {

        return HardwareError{
            "Unsupported CPU architecture",
            0
        };
    }

    cpu.model = get_cpu_model();

    cpu.logical_processors = GetActiveProcessorCount(
        ALL_PROCESSOR_GROUPS
    );

    if (cpu.logical_processors == 0) {
        const DWORD error = GetLastError();

        return HardwareError{
            "Failed to retrieve logical processor count",
            error
        };
    }

    if (auto error = detect_cpu_topology(cpu)) {
        return error;
    }

    if (cpu.physical_cores > cpu.logical_processors) {
        return HardwareError{
            "Inconsistent CPU topology",
            0
        };
    }

    if (auto error = detect_cpu_features(cpu.features)) {
        return error;
    }

    return std::nullopt;
}

// Complete hardware detection
HardwareResult detect_hardware(GpuProbe probe) {
    HardwareProfile profile{};

    if (auto error = detect_cpu(profile.cpu)) {
        return *error;
    }

    profile.gpu = detect_gpus(probe);
    SYSTEM_POWER_STATUS power{};
    if (GetSystemPowerStatus(&power) && power.ACLineStatus <= 1)
        profile.ac_power = power.ACLineStatus == 1;
    const auto role = PowerDeterminePlatformRoleEx(POWER_PLATFORM_ROLE_V2);
    if (role == PlatformRoleMobile || role == PlatformRoleSlate) profile.platform = Platform::mobile;
    if (role == PlatformRoleDesktop || role == PlatformRoleWorkstation) profile.platform = Platform::desktop;
    for (auto& gpu : profile.gpu.adapters) {
        if (gpu.kind == GpuKind::integrated || gpu.detachable == false) gpu.deployment = profile.platform;
    }
    // Windows reports throttle-adjusted values, not measured boost frequencies.
    struct ProcessorPower { ULONG number, max, current, limit, max_idle, idle; };
    std::vector<ProcessorPower> rows(profile.cpu.logical_processors);
    if (!rows.empty() && CallNtPowerInformation(ProcessorInformation, nullptr, 0, rows.data(),
        static_cast<ULONG>(rows.size() * sizeof(ProcessorPower))) == 0) {
        for (const auto& row : rows) {
            if (row.max > profile.cpu.max_mhz.value_or(0)) profile.cpu.max_mhz = row.max;
            if (row.current > profile.cpu.current_mhz.value_or(0)) profile.cpu.current_mhz = row.current;
            if (row.limit > profile.cpu.limit_mhz.value_or(0)) profile.cpu.limit_mhz = row.limit;
        }
    }

    // A sleeping adapter can delay live queries. Sample host RAM afterwards.
    if (auto error = detect_ram(profile.ram)) {
        return *error;
    }

    return profile;
}
