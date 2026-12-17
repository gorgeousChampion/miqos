#include "llama_runtime.hpp"

namespace miqos::execution {
using namespace llama;
namespace {
void record(Metrics& s, const GpuTelemetry& t) {
    ++s.gpu_samples;
    if (t.temperature_deci_c) {
        if (!s.first_temp) s.first_temp = *t.temperature_deci_c;
        s.last_temp = *t.temperature_deci_c;
        s.peak_temp = std::max(s.peak_temp, s.last_temp);
    }
    if (t.enforced_mw) {
        s.limit_mw = *t.enforced_mw;
        s.max_limit_mw = std::max(s.max_limit_mw, s.limit_mw);
        if (!s.min_limit_mw || s.limit_mw < s.min_limit_mw) s.min_limit_mw = s.limit_mw;
    }
    if (t.draw_mw) s.peak_power = std::max(s.peak_power, *t.draw_mw);
    if (t.graphics_mhz) {
        if (!s.min_clock || s.min_clock > *t.graphics_mhz) s.min_clock = *t.graphics_mhz;
        s.max_clock = std::max(s.max_clock, *t.graphics_mhz);
    }
}

bool abort_requested(void* p) { return cancelled(*static_cast<Channel*>(p)); }
bool keep_loading(float, void* p) { return !abort_requested(p); }

void generate(Channel& c, Api& api, Guard& guard, ggml_backend_dev_t device, FILE* file) {
    const auto& j = c.job;
    auto& s = c.stats;
    ggml_backend_dev_t devices[]{device, nullptr};
    auto mp = api.llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = static_cast<int>(j.offload);
    mp.main_gpu = 0;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    mp.progress_callback = keep_loading;
    mp.progress_callback_user_data = &c;
    require(!cancelled(c), "Cancelled before loading.");
    const auto start = Clock::now();
    std::unique_ptr<llama_model, decltype(api.llama_model_free)> model(
        api.llama_model_load_from_file_ptr(file, mp), api.llama_model_free);
    s.load_ms = elapsed(start);
    require(model && !cancelled(c), "Model load failed, cancelled or allocation refused.");
    require(api.llama_model_n_layer(model.get()) == static_cast<int>(j.layers), "Model layer count changed.");
    const auto* vocab = api.llama_model_get_vocab(model.get());
    require(vocab && api.llama_vocab_n_tokens(vocab) > 0, "Vocabulary is unavailable.");
    std::vector<llama_token> input(std::min(j.context, 16384u));
    int count = api.llama_tokenize(vocab, j.prompt, static_cast<int>(std::strlen(j.prompt)), input.data(),
                                   static_cast<int>(input.size()), true, false);
    require(count > 0 && static_cast<Count>(count) <= j.context - j.tokens,
            "Prompt plus requested reply exceeds context or tokenizer limit.");
    s.input = static_cast<Count>(count);
    const auto setup = Clock::now();
    auto cp = api.llama_context_default_params();
    cp.n_ctx = j.context;
    cp.n_seq_max = 1;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = static_cast<int>(j.threads);
    cp.offload_kqv = j.gpu_cache;
    cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = j.q8_keys ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.abort_callback = abort_requested;
    cp.abort_callback_data = &c;
    std::unique_ptr<llama_context, decltype(api.llama_free)> context(
        api.llama_init_from_model(model.get(), cp), api.llama_free);
    require(context && !cancelled(c), "Context initialization or cache allocation failed.");
    auto* ctx = context.get();
    s.context_allocated = api.llama_n_ctx(ctx);
    require(api.llama_n_ctx(ctx) >= j.context && api.llama_n_ctx(ctx) <= (j.context + 255u) / 256u * 256u,
            "Backend changed the context beyond the estimated range.");
    std::unique_ptr<llama_batch_ext, decltype(api.llama_batch_ext_free)> batch(
        api.llama_batch_ext_init(ctx), api.llama_batch_ext_free);
    require(batch != nullptr, "Cannot allocate decode batch.");
    s.context_ms = elapsed(setup);
    llama_pos position = 0;
    const auto decode = [&](std::span<const llama_token> tokens) {
        require(!cancelled(c), "Cancelled or runtime budget exceeded.");
        api.llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto idx = api.llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(idx >= 0 && api.llama_batch_ext_set_pos(batch.get(), idx, &position) &&
                api.llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == tokens.size()),
                "Batch construction failed.");
            ++position;
        }
        require(api.llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Decode failed, cancelled or out of cache space.");
        api.llama_synchronize(ctx);
    };
    const auto prefill = Clock::now();
    for (Count offset = 0; offset < s.input; offset += 128) {
        decode({input.data() + offset, std::min(128u, s.input - offset)});
    }
    s.prompt_ms = elapsed(prefill);
    Clock::time_point first{};
    std::vector<Clock::time_point> times;
    times.reserve(j.tokens);
    while (s.output < j.tokens) {
        require(!cancelled(c), "Cancelled or runtime budget exceeded.");
        const float* logits = api.llama_get_logits_ith(ctx, -1);
        require(logits, "No output logits.");
        const auto best = std::max_element(logits, logits + api.llama_vocab_n_tokens(vocab));
        require(std::isfinite(*best), "Invalid model output.");
        const auto token = static_cast<llama_token>(best - logits);
        if (api.llama_vocab_is_eog(vocab, token)) break;
        char piece[4096];
        const auto bytes = api.llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        require(bytes >= 0 && bytes <= static_cast<int>(sizeof(piece)), "Invalid token encoding.");
        emit(c, {piece, static_cast<size_t>(bytes)});
        times.push_back(Clock::now());
        if (!s.output++) {
            first = Clock::now();
            s.first_ms = elapsed(start);
            guard.decoding = true;
            require(guard.measure(), "Runtime budget exceeded at start of generation.");
        }
        if (s.output < j.tokens) decode({&token, 1});
    }
    require(s.output > 0, "End of generation before the first token.");
    s.generation_ms = elapsed(first);
    s.window = (s.output - 1) / 2;
    s.early_ms = std::chrono::duration<double, std::milli>(times[s.window] - times.front()).count();
    s.late_ms = std::chrono::duration<double, std::milli>(times.back() - times[s.output - 1 - s.window]).count();
    require(guard.measure(), "Runtime budget exceeded during generation.");
    guard.decoding = false;
}

} // namespace

void run_llama(Channel& c) {
    const auto& j = c.job;
    require(j.context && j.context <= 1048576 && j.tokens && j.tokens < j.context &&
            j.threads && j.threads <= 1024 && j.layers && j.layers <= 256 &&
            j.offload <= j.layers + 1 && (j.offload != 0) == j.need.luid.has_value() &&
            (j.need.luid ? j.target == Target::vulkan || j.target == Target::cuda : j.target == Target::cpu) &&
            strnlen_s(j.prompt, std::size(j.prompt)) < std::size(j.prompt) &&
            wcsnlen_s(j.directory, std::size(j.directory)) < std::size(j.directory) &&
            !cancelled(c), "Invalid worker configuration.");
    // The official DLL uses the release UCRT, even when Miqos is a Debug
    // build. A FILE* belongs to the CRT that created it.
    const auto crt = LoadLibraryExW(L"ucrtbase.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    require(crt, "Cannot open the system release CRT.");
    const auto open_handle = symbol<int (*)(intptr_t, int)>(crt, "_open_osfhandle");
    const auto open_stream = symbol<FILE* (*)(int, const char*)>(crt, "_fdopen");
    const auto close_stream = symbol<int (*)(FILE*)>(crt, "fclose");
    const int fd = open_handle(reinterpret_cast<intptr_t>(j.file), _O_RDONLY | _O_BINARY);
    require(fd >= 0, "Missing model handle.");
    std::unique_ptr<FILE, int (*)(FILE*)> file(open_stream(fd, "rb"), close_stream);
    require(file != nullptr, "Cannot open the locked model.");
    Api api(j);
    const auto block = symbol<decltype(&ggml_blck_size)>(api.base, "ggml_blck_size");
    const auto bytes = symbol<decltype(&ggml_type_size)>(api.base, "ggml_type_size");
    require(block(GGML_TYPE_F16) == 1 && bytes(GGML_TYPE_F16) == 2 &&
            (!j.q8_keys || (block(GGML_TYPE_Q8_0) == 32 && bytes(GGML_TYPE_Q8_0) == 34)),
            "Installed cache layout disagrees with the planned block size.");
    api.llama_log_set([](ggml_log_level level, const char* message, void* user) {
        if (level != GGML_LOG_LEVEL_ERROR || !message) return;
        static SRWLOCK lock = SRWLOCK_INIT;
        AcquireSRWLockExclusive(&lock);
        auto& text = static_cast<Channel*>(user)->backend_error;
        auto pos = strnlen_s(text, sizeof(text));
        for (; *message && pos + 1 < sizeof(text); ++message)
            text[pos++] = *message >= 32 && *message < 127 ? *message : ' ';
        ReleaseSRWLockExclusive(&lock);
    }, &c);
    auto cpu = api.attach(api.cpu);
    require(api.ggml_backend_reg_dev_count(cpu) == 1, "Unexpected CPU backend.");
    const auto gpu = j.need.luid ? selected_gpu(snapshot(j), j) : GpuInfo{};
    auto device = j.need.luid ? api.select(gpu) : nullptr;
    api.llama_backend_init();
    struct Backend {
        Api& api;
        ~Backend() { api.llama_backend_free(); }
    } backend{api};
    const auto fresh = snapshot(j);
    if (fresh.ac_power) c.stats.ac_start = *fresh.ac_power;
    auto target = selected_gpu(fresh, j);
    require(target.pci_address == gpu.pci_address && fresh.cpu.physical_cores >= j.threads,
            "Hardware identity changed.");
    Guard guard(c, fresh);
    if (j.need.luid) record(c.stats, target.telemetry);
    std::jthread telemetry;
    if (j.need.luid && j.telemetry && target.vendor_id == 0x10de) {
        telemetry = std::jthread([&](std::stop_token stop) {
            try {
                for (unsigned i = 1; !stop.stop_requested(); ++i) {
                    std::this_thread::sleep_for(20ms);
                    if (i % 25 == 0) {
                        auto current = fresh.gpu.adapters;
                        for (auto& g : current) g.telemetry = {};
                        probe_nvml(current);
                        for (const auto& g : current)
                            if (g.adapter_luid == target.adapter_luid) record(c.stats, g.telemetry);
                    }
                }
            } catch (...) { /* Optional telemetry cannot interrupt decoding. */ }
        });
    }
    generate(c, api, guard, device, file.get());
    if (telemetry.joinable()) {
        telemetry.request_stop();
        telemetry.join();
    }
    guard.finish();
    SYSTEM_POWER_STATUS status{};
    if (GetSystemPowerStatus(&status) && status.ACLineStatus <= 1) c.stats.ac_end = status.ACLineStatus;
    if (j.need.luid) {
        require(c.stats.peak_local > 0, "GPU allocation could not be verified.");
        record(c.stats, selected_gpu(snapshot(j), j).telemetry);
    }
}
} // namespace miqos::execution
