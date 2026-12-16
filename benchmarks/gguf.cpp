#include "gguf.hpp"
#include "gguf_fixture.hpp"

#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <utility>

// Generate in a separate process. Never overwrite an existing file or
// fall back to writing a large, dense payload on non-sparse filesystems.
static int create_fixture(const wchar_t* path) {
    using namespace fixture;
    constexpr U32 tensors = 512;
    constexpr U32 tokens = 32768;
    Bytes data = header(tensors, 8) + arch() +
        field("general.file_type", 4, u32(1)) +
        field("llama.context_length", 4, u32(4096)) +
        field("llama.block_count", 4, u32(32)) +
        field("llama.embedding_length", 4, u32(4096)) +
        field("llama.attention.head_count", 4, u32(32)) +
        field("llama.attention.head_count_kv", 4, u32(8)) +
        field("tokenizer.ggml.tokens", 9, u32(8) + u64(tokens));
    for (U32 i = 0; i < tokens; ++i) data += text("token_" + std::to_string(i));
    U64 payload = 0;
    for (U32 i = 0; i < tensors; ++i) {
        data += tensor("matrix_" + std::to_string(i), 1, {1024, 1024}, payload);
        payload += 2ULL * 1024 * 1024;
    }
    data = pad(std::move(data));
    HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        std::cerr << "Cannot create new fixture (" << GetLastError() << ")\n";
        return 1;
    }
    DWORD written{};
    LARGE_INTEGER size{};
    size.QuadPart = static_cast<LONGLONG>(payload + data.size());
    const bool ok = DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &written, nullptr) &&
        WriteFile(file, data.data(), static_cast<DWORD>(data.size()), &written, nullptr) &&
        written == data.size() && SetFilePointerEx(file, size, nullptr, FILE_BEGIN) && SetEndOfFile(file);
    if (!ok) std::cerr << "Cannot write sparse fixture (" << GetLastError() << ")\n";
    CloseHandle(file);
    return ok ? 0 : 1;
}

int wmain(int argc, wchar_t** argv) {
    if (argc == 3 && std::wstring_view(argv[1]) == L"--create-fixture") return create_fixture(argv[2]);
    if (argc != 2) return 1;
    const std::filesystem::path path(argv[1]);
    using Clock = std::chrono::steady_clock;
    std::array<double, 20> times{};
    for (std::size_t i = 0; i <= times.size(); ++i) {
        const auto start = Clock::now();
        const auto result = miqos::gguf::inspect(path);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto* info = std::get_if<miqos::gguf::Inspection>(&result);
        if (!info) {
            std::cerr << std::get<miqos::gguf::Error>(result).message << '\n';
            return 1;
        }
        if (i == 0) {
            std::cout << "file=" << info->file_bytes << " payload=" << info->weight_bytes
                      << " tensors=" << info->tensors.size() << " first_ms=" << ms << '\n';
        } else {
            times[i - 1] = ms;
        }
    }
    PROCESS_MEMORY_COUNTERS_EX memory{};
    IO_COUNTERS io{};
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory)) ||
        !GetProcessIoCounters(GetCurrentProcess(), &io)) return 1;
    std::sort(times.begin(), times.end());
    std::cout << "warm_ms min=" << times.front() << " median=" << (times[9] + times[10]) / 2
              << " p95=" << times[18] << " max=" << times.back()
              << "\npeak_ws_bytes=" << memory.PeakWorkingSetSize
              << " private_bytes=" << memory.PrivateUsage
              << " process_read_bytes=" << io.ReadTransferCount << '\n';
}
