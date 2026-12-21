#pragma once

#include "llama_runtime.hpp"

namespace miqos::execution::llama {
// The model owns this view. Never reopen the path, read payload bytes,
// or treat an unrelated MEM_MAPPED allocation as the model.
struct ModelView {
    void* base{};
    SIZE_T extent{};
};

inline ModelView model_view(HANDLE file, Bytes bytes) {
    std::wstring expected(32768, L'\0'), actual(32768, L'\0');
    auto length = GetFinalPathNameByHandleW(file, expected.data(), static_cast<DWORD>(expected.size()), VOLUME_NAME_NT);
    require(length && length < expected.size(), "Cannot identify the mapped model handle.");
    expected.resize(length);
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const auto last = reinterpret_cast<uintptr_t>(info.lpMaximumApplicationAddress);
    uintptr_t address{};
    for (unsigned i = 0; address < last && i < 262144; ++i) {
        MEMORY_BASIC_INFORMATION region{};
        require(VirtualQuery(reinterpret_cast<void*>(address), &region, sizeof(region)) == sizeof(region),
                "Could not verify the model view.");
        if (region.Type == MEM_MAPPED && region.State == MEM_COMMIT &&
            region.AllocationBase == region.BaseAddress && region.Protect == PAGE_READONLY &&
            region.RegionSize >= bytes && region.RegionSize - bytes < info.dwPageSize) {
            const auto n = K32GetMappedFileNameW(GetCurrentProcess(), region.BaseAddress,
                                                 actual.data(), static_cast<DWORD>(actual.size()));
            if (n == expected.size() && expected == std::wstring_view(actual.data(), n))
                return {region.BaseAddress, region.RegionSize};
        }
        const auto next = reinterpret_cast<uintptr_t>(region.BaseAddress) + region.RegionSize;
        require(next > address, "Invalid virtual region.");
        address = next;
    }
    require(address >= last, "Incomplete model view inspection.");
    return {};
}

// Independent opt-in for a small whole view. The pinned backend's mlock
// retry changes working-set policy and must never be invoked.
struct ViewLock {
    ModelView view;
    bool held{};
    ViewLock(ModelView v, Bytes requested, Metrics& s) : view(v) {
        if (!requested) return;
        SIZE_T minimum{}, maximum{};
        if (!GetProcessWorkingSetSize(GetCurrentProcess(), &minimum, &maximum)) {
            s.lock_error = GetLastError();
        } else if (!optimization::lock_allowed(v.extent, requested, minimum, maximum)) {
            s.lock_error = ERROR_WORKING_SET_QUOTA;
        } else if (!VirtualLock(v.base, v.extent)) {
            s.lock_error = GetLastError();
        } else {
            held = true;
            s.locked_bytes = v.extent;
        }
    }
    ViewLock(const ViewLock&) = delete;
    ViewLock& operator=(const ViewLock&) = delete;
    bool release() noexcept {
        if (held && !VirtualUnlock(view.base, view.extent)) return false;
        held = false;
        return true;
    }
    ~ViewLock() { release(); }
};

#ifdef MIQOS_PROBE
// Query valid bits without faulting in the sampled pages.
inline void sample_view(ModelView view, Metrics& s) {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const auto pages = view.extent / info.dwPageSize;
    const auto n = static_cast<Count>(std::min<SIZE_T>(1024, pages));
    if (!n) return;
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> sample(n);
    for (Count i = 0; i < n; ++i)
        sample[i].VirtualAddress = static_cast<char*>(view.base) + (i * pages / n) * info.dwPageSize;
    if (!K32QueryWorkingSetEx(GetCurrentProcess(), sample.data(), static_cast<DWORD>(n * sizeof(sample[0]))))
        return;
    s.sampled_pages = n;
    for (const auto& page : sample) s.valid_pages += static_cast<Count>(page.VirtualAttributes.Valid);
}
#endif
} // namespace miqos::execution::llama
