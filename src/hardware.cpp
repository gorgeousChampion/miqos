
#include "hardware.hpp"
#include <iostream>
#include <iomanip>
#include <windows.h>
#include <vector>
#include <string>
#include <map>
#include <intrin.h>
#include <cstring>

using namespace std;

//ram detection

static void detect_ram() {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);

    if (!GlobalMemoryStatusEx(&memory)) {
        cout << "Failed to retrieve RAM information" << endl;
        return;
    }

    constexpr double gib = 1024.0 * 1024 * 1024;

    cout << fixed << setprecision(2);

    cout << "Total RAM: "
         << memory.ullTotalPhys / gib
         << " GiB" << endl;

    cout << "Available RAM: "
         << memory.ullAvailPhys / gib
         << " GiB" << endl;

    cout << "RAM utilization: "
         << memory.dwMemoryLoad
         << "%" << endl;
}

//cpu model detection
static string get_cpu_model() {
    int registers[4]{};

    __cpuid(registers, 0x80000000);

    unsigned int max_leaf =
        static_cast<unsigned int>(registers[0]);

    if (max_leaf < 0x80000004u) {
        return "Unknown CPU";
    }

    char brand[49]{};

    for (int i = 0; i < 3; i++) {
        __cpuid(registers, 0x80000002u + i);

        memcpy(
            brand + i * 16,
            registers,
            16
        );
    }

    string model(brand);

    size_t first = model.find_first_not_of(' ');
    size_t last = model.find_last_not_of(' ');

    if (first == string::npos) {
        return "Unknown CPU";
    }

    return model.substr(first, last - first + 1);
}

//cpu architecture detection
static string get_cpu_architecture(WORD architecture) {
    switch (architecture) {
        case PROCESSOR_ARCHITECTURE_AMD64:
            return "x86-64";

        case PROCESSOR_ARCHITECTURE_INTEL:
            return "x86";

        case PROCESSOR_ARCHITECTURE_ARM64:
            return "ARM64";

        case PROCESSOR_ARCHITECTURE_ARM:
            return "ARM";

        default:
            return "Unknown";
    }
}

//physical core detection and heterogeneous CPU topology detection
static void detect_cpu_topology() {
    DWORD buffer_size = 0;

    BOOL result = GetLogicalProcessorInformationEx(
        RelationProcessorCore,
        nullptr,
        &buffer_size
    );

    if (result ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER ||
        buffer_size == 0) {

        cout << "Failed to determine CPU buffer size"
             << endl;
        return;
    }

    vector<unsigned char> buffer(buffer_size);

    while (true) {
        DWORD returned_size =
            static_cast<DWORD>(buffer.size());

        result = GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
            >(buffer.data()),
            &returned_size
        );

        if (result) {
            buffer_size = returned_size;
            break;
        }

        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER ||
            returned_size <= buffer.size()) {

            cout << "Failed to retrieve CPU topology"
                 << endl;
            return;
        }

        buffer.resize(returned_size);
    }

    unsigned int physical_cores = 0;

    map<unsigned int, unsigned int> core_classes;

    size_t offset = 0;

    while (offset < buffer_size) {

        if (buffer_size - offset < 2 * sizeof(DWORD)) {
            cout << "Invalid CPU topology record" << endl;
            return;
        }

        auto* info = reinterpret_cast<
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX
        >(buffer.data() + offset);

        if (info->Size == 0 ||
            info->Size > buffer_size - offset) {

            cout << "Invalid CPU topology record size"
                 << endl;
            return;
        }

        if (info->Relationship == RelationProcessorCore) {
            physical_cores++;

            unsigned int efficiency_class =
                info->Processor.EfficiencyClass;

            core_classes[efficiency_class]++;
        }

        offset += info->Size;
    }

    cout << "Physical cores: "
         << physical_cores << endl;

    if (core_classes.size() == 1) {
        cout << "CPU core classes: 1 reported"
             << endl;
    }
    else if (core_classes.size() > 1) {
        cout << "Heterogeneous CPU topology detected"
             << endl;

        unsigned int lowest_class =
            core_classes.begin()->first;

        unsigned int highest_class =
            core_classes.rbegin()->first;

        for (const auto& entry : core_classes) {
            cout << "Core class "
                 << entry.first << ": "
                 << entry.second << " cores";

            if (entry.first == highest_class) {
                cout << " (Higher performance)";
            }
            else if (entry.first == lowest_class) {
                cout << " (Higher efficiency)";
            }

            cout << endl;
        }
    }
}

//cpu instruction set detection
static void detect_cpu_features() {
    int registers[4]{};

    __cpuid(registers, 0);

    int max_leaf = registers[0];

    if (max_leaf < 1) {
        cout << "CPU feature information unavailable"
             << endl;
        return;
    }

    __cpuid(registers, 1);

    bool sse42 =
        (registers[2] & (1u << 20)) != 0;

    bool osxsave =
        (registers[2] & (1u << 27)) != 0;

    bool avx_hardware =
        (registers[2] & (1u << 28)) != 0;

    bool fma_hardware =
        (registers[2] & (1u << 12)) != 0;

    unsigned long long xcr0 = 0;

    if (osxsave) {
        xcr0 = _xgetbv(0);
    }

    bool avx_os =
        (xcr0 & 0x6) == 0x6;

    bool avx = avx_hardware && avx_os;
    bool fma = fma_hardware && avx;

    bool avx2 = false;
    bool avx512f = false;

    if (max_leaf >= 7) {
        __cpuidex(registers, 7, 0);

        avx2 =
            avx &&
            (registers[1] & (1u << 5)) != 0;

        bool avx512_os =
            (xcr0 & 0xE6) == 0xE6;

        avx512f =
            avx &&
            avx512_os &&
            (registers[1] & (1u << 16)) != 0;
    }

    cout << "SSE4.2: "
         << (sse42 ? "Supported" : "Not supported")
         << endl;

    cout << "AVX: "
         << (avx ? "Supported" : "Not supported")
         << endl;

    cout << "AVX2: "
         << (avx2 ? "Supported" : "Not supported")
         << endl;

    cout << "FMA: "
         << (fma ? "Supported" : "Not supported")
         << endl;

    cout << "AVX-512F: "
         << (avx512f ? "Supported" : "Not supported")
         << endl;
}

//complete CPU detection 
static void detect_cpu() {
    SYSTEM_INFO cpu{};

    GetNativeSystemInfo(&cpu);

    cout << "CPU model: "
         << get_cpu_model() << endl;

    cout << "CPU architecture: "
         << get_cpu_architecture(
                cpu.wProcessorArchitecture
            )
         << endl;

    cout << "Logical processors: "
         << GetActiveProcessorCount(
                ALL_PROCESSOR_GROUPS
            )
         << endl;

    detect_cpu_topology();
    detect_cpu_features();
}

//main function to detect hardware

void detect_hardware() {
    cout << "Detecting hardware..." << endl;

    cout << "\n--- MEMORY ---" << endl;
    detect_ram();

    cout << "\n--- PROCESSOR ---" << endl;
    detect_cpu();

    cout << endl;
}
    