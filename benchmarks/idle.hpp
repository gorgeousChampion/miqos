#pragma once

#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

// Test only. Sample after settling, then walk the working set so the
// experiment's own page inventory cannot inflate the preceding baseline.
inline void idle_measure(const char* phase) {
    auto process = GetCurrentProcess();
    const auto ticks = [process] {
        FILETIME created{}, exited{}, kernel{}, user{};
        if (!GetProcessTimes(process, &created, &exited, &kernel, &user))
            throw std::runtime_error("CPU time unavailable");
        auto value = [](FILETIME t) { return (ULONG64(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
        return value(kernel) + value(user);
    };
    Sleep(1000);
    IO_COUNTERS before{}, after{};
    if (!GetProcessIoCounters(process, &before)) throw std::runtime_error("I/O counters unavailable");
    auto start = GetTickCount64();
    auto cpu = ticks();
    std::array<SIZE_T, 20> ws{};
    PROCESS_MEMORY_COUNTERS_EX counters{};
    for (auto& v : ws) {
        Sleep(200);
        if (!K32GetProcessMemoryInfo(process, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
            throw std::runtime_error("Process counters unavailable");
        v = counters.WorkingSetSize;
    }
    auto duration = GetTickCount64() - start;
    const auto percent = double(ticks() - cpu) / (100. * duration * GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    if (!GetProcessIoCounters(process, &after)) throw std::runtime_error("I/O counters unavailable");
    std::sort(ws.begin(), ws.end());
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    std::vector<ULONG_PTR> storage(ws.back()/si.dwPageSize + 4096);
    auto data = reinterpret_cast<PSAPI_WORKING_SET_INFORMATION*>(storage.data());
    if (!K32QueryWorkingSet(process, data, static_cast<DWORD>(storage.size() * sizeof(ULONG_PTR))))
        throw std::runtime_error("Cannot classify the working set");
    SIZE_T shareable{}, image{};
    MEMORY_BASIC_INFORMATION region{};
    for (SIZE_T i = 0; i < data->NumberOfEntries; ++i) {
        auto page = data->WorkingSetInfo[i];
        if (page.Shared) shareable += si.dwPageSize;
        auto address = page.VirtualPage * si.dwPageSize;
        if (address - reinterpret_cast<ULONG_PTR>(region.BaseAddress) >= region.RegionSize &&
            !VirtualQuery(reinterpret_cast<void*>(address), &region, sizeof(region))) continue;
        if (region.Type == MEM_IMAGE) image += si.dwPageSize;
    }
    std::fprintf(stderr, "\nFOOTPRINT phase=%s duration_ms=%llu cpu_pct=%.4f median_ws=%zu min_ws=%zu max_ws=%zu "
                 "private_commit=%zu shareable_pages_bytes=%zu image_bytes=%zu "
                 "read_bytes=%llu write_bytes=%llu other_bytes=%llu\n", phase, duration, percent,
                 ws[10], ws.front(), ws.back(), counters.PrivateUsage, shareable, image,
                 after.ReadTransferCount - before.ReadTransferCount,
                 after.WriteTransferCount - before.WriteTransferCount,
                 after.OtherTransferCount - before.OtherTransferCount);
}
