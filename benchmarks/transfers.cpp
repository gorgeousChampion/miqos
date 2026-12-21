#include "llama_runtime.hpp"
#include <array>
#include <iostream>
#include <sstream>

namespace {
using namespace miqos;
using namespace miqos::execution;
using namespace miqos::execution::llama;

// A bounded, synchronous GGML copy workload. This includes API, staging
// and synchronization costs. Never equate this rate to physical bus speed.
void copy_trial(Channel& c) {
    Api api(c.job);
    api.llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    const auto cpu = api.attach(api.cpu);
    const auto gpu = selected_gpu(snapshot(c.job), c.job);
    auto device = c.job.need.luid ? api.select(gpu.pci_address) : api.ggml_backend_reg_dev_get(cpu, 0);
    const auto fresh = snapshot(c.job);
    Guard guard(c, fresh);
    constexpr size_t bytes = 32 * mib;
#define GET(fn) const auto fn = symbol<decltype(&::fn)>(api.base, #fn)
    GET(ggml_init);
    GET(ggml_free);
    GET(ggml_new_tensor_1d);
    GET(ggml_backend_dev_init);
    GET(ggml_backend_alloc_ctx_tensors);
    GET(ggml_backend_buffer_free);
    GET(ggml_backend_free);
    GET(ggml_backend_tensor_set);
    GET(ggml_backend_tensor_get);
    GET(ggml_backend_tensor_copy);
    GET(ggml_backend_synchronize);
#undef GET
    {
        std::unique_ptr<ggml_backend, decltype(ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
        std::unique_ptr<ggml_context, decltype(ggml_free)> ctx(ggml_init({mib, nullptr, true}), ggml_free);
        require(backend && ctx, "Copy context unavailable.");
        auto* a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, bytes / sizeof(float));
        auto* b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, bytes / sizeof(float));
        std::unique_ptr<ggml_backend_buffer, decltype(ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        require(buffer && a && b, "Copy buffer allocation failed.");
        std::vector<unsigned char> input(bytes), output(bytes);
        for (size_t i = 0; i < bytes; ++i) input[i] = static_cast<unsigned char>(i % 251);
        auto measure = [&](std::string label, auto transfer) {
            std::array<double, 15> ms{};
            transfer();
            ggml_backend_synchronize(backend.get());
            for (auto& t : ms) {
                require(!cancelled(c), "Copy cancelled.");
                const auto start = Clock::now();
                transfer();
                ggml_backend_synchronize(backend.get());
                t = elapsed(start);
            }
            std::sort(ms.begin(), ms.end());
            std::ostringstream report;
            report << label << " median_ms=" << ms[7] << " payload_GB_s=" << bytes / ms[7] / 1e6 << '\n';
            emit(c, report.str());
        };
        measure("write", [&]{ ggml_backend_tensor_set(a, input.data(), 0, bytes); });
        measure("copy", [&]{ ggml_backend_tensor_copy(a, b); });
        measure("read", [&]{ ggml_backend_tensor_get(b, output.data(), 0, bytes); });
        require(input == output, "Copy validation failed.");
    }
    guard.finish();
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc == 3 && std::wstring_view(argv[1]) == L"--worker") return serve(argv[2], copy_trial);
        if (argc != 3) return 1;
        const bool gpu = std::wstring_view(argv[1]) == L"gpu";
        if (!gpu && std::wstring_view(argv[1]) != L"cpu") return 1;
        Launch j{};
        j.target = gpu ? Target::vulkan : Target::cpu;
        j.policy.ram.cap_bytes = 1536 * mib;
        if (gpu) j.policy.gpu.cap_bytes = 768 * mib;
        const auto hw = std::get<HardwareProfile>(detect_hardware(gpu ? GpuProbe::windows : GpuProbe::passive));
        const auto limits = budget_resources(hw, j.policy);
        j.ram = limits.ram;
        j.parent = limits.query_process_id;
        j.need.host_bytes = 512 * mib;
        if (gpu) {
            for (const auto& o : limits.options) {
                if (o.kind == GpuKind::discrete && o.memory.allowed_bytes >= 768 * mib) {
                    j.gpu = o;
                    j.need = {512 * mib, 512 * mib, 128 * mib, o.adapter_luid};
                    break;
                }
            }
            require(j.need.luid.has_value(), "No usable discrete adapter.");
        }
        require(limits.fits(j.need), "Insufficient allowance for copy trial.");
        j.host_commit = j.need.host_bytes;
        j.identity = identify(hw, j.need);
        auto dir = fs::canonical(argv[2]);
        require(dir.native().size() < std::size(j.directory) && GetDriveTypeW(dir.root_path().c_str()) == DRIVE_FIXED,
                "Expected a local engine directory.");
        std::copy(dir.native().begin(), dir.native().end(), std::begin(j.directory));
        // The supervisor requires a read handle. No model is involved.
        auto empty = own(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_EXISTING, 0, nullptr));
        j.file = empty.get();
        return supervise(j, {});
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
