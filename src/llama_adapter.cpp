#include "model_view.hpp"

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

ggml_type ggml_precision(Precision type) {
    switch (type) {
    case Precision::f16: return GGML_TYPE_F16;
    case Precision::bf16: return GGML_TYPE_BF16;
    case Precision::q8: return GGML_TYPE_Q8_0;
    case Precision::q4: return GGML_TYPE_Q4_0;
    }
    throw std::runtime_error("Unknown cache precision.");
}

// Observe the actual, persistent weight buffers used by the first graph.
// Returning false to the scheduler query avoids per-node synchronization.
struct PlacementObserver {
    Api& api;
    ggml_backend_buffer_type_t cpu, gpu;
    moe::Audit audit;
    bool invalid{}, done{};
    ModelView view{};
#ifdef MIQOS_PROBE
    probe::Parity* capture{};
#endif

    static bool inspect(ggml_tensor* node, bool ask, void* data) noexcept {
        auto& self = *static_cast<PlacementObserver*>(data);
#ifdef MIQOS_PROBE
        // Query only the direct replay. Per-node synchronization affects timing.
        if (self.capture && node->type == GGML_TYPE_I32 &&
            (node->op == GGML_OP_TOP_K || node->op == GGML_OP_ARGSORT) &&
            node->ne[0] >= 8 && node->ne[1] > 0 && node->ne[1] <= probe::Parity::max_prompt &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->nb[0] == sizeof(int)) {
            if (ask) return true;
            auto& p = *self.capture;
            if (p.layers >= std::size(p.route)) { self.invalid = true; return false; }
            const auto layer = p.layers++;
            p.rows[layer] = static_cast<unsigned>(node->ne[1]);
            for (unsigned i = 0; i < p.rows[layer]; ++i)
                self.api.ggml_backend_tensor_get(node, p.route[layer] + 8*i, node->nb[1]*i, 8*sizeof(int));
            return true;
        }
#endif
        if (!ask || self.done || self.invalid) return false;
        try {
            for (auto* t : node->src) {
                if (!t || !t->buffer || self.api.ggml_backend_buffer_get_usage(t->buffer) !=
                        GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
                const auto type = self.api.ggml_backend_buffer_get_type(t->buffer);
                // b13361 wraps mapped CPU tensors in a distinct buffer
                // type. Check the actual host allocation and tensor span.
                const auto ptr = reinterpret_cast<uintptr_t>(t->data);
                const auto base = reinterpret_cast<uintptr_t>(self.view.base);
                const bool host = self.view.base
                    ? self.api.ggml_backend_buffer_is_host(t->buffer) && ptr >= base &&
                      ptr - base < self.view.extent && self.api.ggml_nbytes(t) <= self.view.extent - (ptr - base)
                    : type == self.cpu;
                if (!type || (type != self.gpu && !host)) {
                    self.invalid = true;
                    break;
                }
                const auto* label = self.api.ggml_backend_buffer_name(t->buffer);
                self.audit.observe({t->name, strnlen_s(t->name, sizeof(t->name))}, t,
                    static_cast<Count>(t->type), self.api.ggml_nbytes(t), type == self.gpu, label ? label : "");
            }
        } catch (...) { self.invalid = true; }
        return false;
    }
};

void generate(Channel& c, Api& api, Guard& guard, ggml_backend_dev_t device, FILE* file) {
    const auto& j = c.job;
    auto& s = c.stats;
    ggml_backend_dev_t devices[]{device, nullptr};
    auto mp = api.llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = static_cast<int>(j.offload);
    mp.main_gpu = 0;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    using optimization::Loading;
    const auto mode = j.settings.loading;
    const bool mapped = mode == Loading::mapped;
    s.mmap_supported = api.llama_supports_mmap();
    s.mlock_supported = api.llama_supports_mlock();
    ggml_backend_dev_props props{};
    if (device) api.ggml_backend_dev_get_props(device, &props);
    s.host_buffer = props.caps.host_buffer;
    s.async_upload = props.caps.async && props.caps.events && s.host_buffer;
    const bool supported = mode == Loading::copy || (mapped && s.mmap_supported &&
            (!device || (j.target == Target::cuda && props.caps.mmap_support))) ||
            (mode == Loading::pageable && j.target == Target::cuda && device && !s.host_buffer);
    c.unavailable = !supported;
    require(supported, "Requested loading or transfer mode unavailable.");
    require(!j.lock_limit || (mapped && !j.trial && j.lock_limit <= 32 * mib), "Invalid lock allowance.");
    mp.load_mode = mapped ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    // Otherwise GGML pins the CPU portion of the weights in CUDA_Host.
    // WDDM charges that against non-local usage, even at low offload.
    mp.no_host = j.target == Target::cuda;
    std::optional<PlacementObserver> observer;
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (j.moe_plan.count) {
        require(j.moe_plan.count <= std::size(c.weights) && j.cache == Cache::f16 &&
                j.target != Target::vulkan && !j.settings.flash,
                "Unsupported worker MoE configuration.");
        const auto cpu_type = api.ggml_backend_cpu_buffer_type();
        const auto gpu_type = device ? api.ggml_backend_dev_buffer_type(device) : nullptr;
        require(cpu_type && (!device || (gpu_type && gpu_type != cpu_type)), "Unknown backend buffer types.");
        observer.emplace(PlacementObserver{api, cpu_type, gpu_type,
            moe::Audit({c.weights, j.moe_plan.count}, j.moe_plan, j.layers, j.offload, s.placement)});
        patterns = expert_patterns(j.layers + 1 - j.offload, j.moe_plan.cpu_prefix);
        require(patterns.size() + 1 <= api.llama_max_tensor_buft_overrides(), "Too many tensor overrides.");
        // Finish owning strings before borrowing c_str(). Both containers
        // outlive the context and model, including all failure exits.
        for (const auto& pattern : patterns) overrides.push_back({pattern.c_str(), cpu_type});
        overrides.push_back({nullptr, nullptr});
        if (!patterns.empty()) mp.tensor_buft_overrides = overrides.data();
    }
    mp.progress_callback = keep_loading;
    mp.progress_callback_user_data = &c;
    require(!cancelled(c), "Cancelled before loading.");
#ifdef MIQOS_PROBE
    c.trace.load_start = probe::now();
    auto cpu = probe::cpu_ms();
#endif
    const auto start = Clock::now();
    std::unique_ptr<llama_model, decltype(api.llama_model_free)> model(
        api.llama_model_load_from_file_ptr(file, mp), api.llama_model_free);
    s.load_ms = elapsed(start);
    require(model && !cancelled(c), "Model load failed, cancelled or allocation refused.");
    require(InterlockedCompareExchange(&c.load_confirmed, 0, 0) == 1, "Backend load mode not confirmed.");
    ModelView view{};
    if (mapped) {
        view = model_view(j.file, j.file_bytes);
        require(view.base && view.extent <= j.need.host_bytes, "Requested read-only model mapping missing.");
        s.view_bytes = view.extent;
        if (observer) observer->view = view;
    }
    ViewLock locked(view, j.lock_limit, s);
    require(guard.measure(), "Resource pressure after loading.");
    {
        std::lock_guard lock(guard.measurements);
        s.faults_loaded = s.page_faults;
    }
    require(api.llama_model_n_layer(model.get()) == static_cast<int>(j.layers), "Model layer count changed.");
    const auto* vocab = api.llama_model_get_vocab(model.get());
    require(vocab && api.llama_vocab_n_tokens(vocab) > 0, "Vocabulary is unavailable.");
    std::vector<llama_token> input(j.context - j.tokens);
    int count = api.llama_tokenize(vocab, c.prompt, static_cast<int>(std::strlen(c.prompt)), input.data(),
                                   static_cast<int>(input.size()), true, false);
    require(count > 0 && static_cast<Count>(count) <= j.context - j.tokens,
            "Prompt plus requested reply exceeds context or tokenizer limit.");
    s.input = static_cast<Count>(count);
#ifdef MIQOS_PROBE
    if (j.probe_options.parity) {
        auto& p = c.trace.parity;
        p.vocab = static_cast<unsigned>(api.llama_vocab_n_tokens(vocab));
        require(observer && p.vocab <= p.max_vocab && s.input <= p.max_prompt &&
                s.input <= j.probe_options.micro && j.tokens <= 64,
                "Parity requires a small single-batch MoE prompt.");
        p.count = s.input;
        std::copy_n(input.data(), p.count, p.input);
    }
    if (j.probe_options.quality) {
        auto& q = c.trace.quality;
        if (j.probe_options.depth) {
            require(j.context == 4096 && j.tokens == 32, "Unexpected retrieval dimensions.");
            probe::retrieval({input.data(), j.context - j.tokens}, s.input, j.probe_options.depth, q,
                [&](const char* text) {
                    std::vector<llama_token> ids(128);
                    const auto n = api.llama_tokenize(vocab, text, static_cast<int>(std::strlen(text)), ids.data(),
                                                       static_cast<int>(ids.size()), false, false);
                    require(n > 0 && n <= static_cast<int>(ids.size()), "Invalid retrieval tokens.");
                    ids.resize(n);
                    return ids;
                });
            s.input = j.context - j.tokens;
        }
        const auto hash = sha256({reinterpret_cast<const char*>(input.data()), s.input * sizeof(llama_token)});
        std::copy(hash.begin(), hash.end(), q.prompt_hash);
    }
#endif
    const auto setup = Clock::now();
    auto cp = api.llama_context_default_params();
    cp.n_ctx = j.context;
    cp.n_seq_max = 1;
    cp.n_batch = j.settings.batch;
    cp.n_ubatch = j.settings.micro;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = static_cast<int>(j.threads);
    cp.moe_cache_size = 0;
    cp.moe_cache_cpu_share = 0;
    if (observer) {
        cp.cb_eval = PlacementObserver::inspect;
        cp.cb_eval_user_data = &*observer;
    }
    cp.offload_kqv = j.gpu_cache;
    cp.op_offload = false;
    cp.flash_attn_type = j.settings.flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
#ifdef MIQOS_PROBE
    cp.n_batch = j.probe_options.batch;
    cp.n_ubatch = j.probe_options.micro;
    if (j.probe_options.flash) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
#endif
    const auto& format = *profile(j.cache);
    cp.type_k = ggml_precision(format.key.type);
    cp.type_v = ggml_precision(format.value.type);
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
    bool verify_settings = j.trial || j.settings != optimization::Settings{};
#ifdef MIQOS_PROBE
    verify_settings = true;
#endif
    if (verify_settings) require(api.llama_n_threads(ctx) == cp.n_threads && api.llama_n_threads_batch(ctx) == cp.n_threads_batch &&
            api.llama_n_batch(ctx) == cp.n_batch && api.llama_n_ubatch(ctx) == cp.n_ubatch,
            "Backend changed requested batch or thread settings.");
    require((j.cache == Cache::f16 && !observer) || InterlockedCompareExchange(&c.cache_confirmed, 0, 0) == 1,
            "Backend did not confirm requested K and V formats.");
    require(cp.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED || InterlockedCompareExchange(&c.flash_confirmed, 0, 0) == 1,
            "Backend did not confirm Flash Attention.");
#ifdef MIQOS_HOLDOUT
    auto& held = c.held;
    held.vocab = static_cast<unsigned>(api.llama_vocab_n_tokens(vocab));
    require(observer && held.vocab && held.vocab <= std::size(held.logits) &&
            s.input <= std::size(held.prompt) && j.tokens <= std::size(held.generated),
            "Unsupported validation configuration.");
    std::copy_n(input.data(), s.input, held.prompt);
    const auto direct = symbol<int32_t (*)(llama_context*, llama_batch)>(api.llama, "llama_decode");
    auto raw_decode = [&](std::span<const llama_token> tokens) {
        llama_batch raw{};
        raw.n_tokens = static_cast<int>(tokens.size());
        raw.token = const_cast<llama_token*>(tokens.data()); // b13361 reads IDs
        require(!cancelled(c) && direct(ctx, raw) == 0, "Direct decode stopped.");
    };
#endif
    llama_pos position = 0;
    const auto decode = [&](std::span<const llama_token> tokens) {
        require(!cancelled(c), "Cancelled or runtime budget exceeded.");
#ifdef MIQOS_HOLDOUT
        if (j.direct) {
            raw_decode(tokens);
        } else {
#endif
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
#ifdef MIQOS_HOLDOUT
        }
#endif
        api.llama_synchronize(ctx);
        if (observer && !observer->done) {
            require(!observer->invalid && observer->audit.complete() &&
                    s.placement.gpu_blocks == (j.offload ? j.offload - 1 : 0),
                    "Missing, unexpected or misplaced MoE weight. Refusing generation.");
            observer->done = true;
        }
    };
    const auto complete = [&](Clock::time_point request_start) {
        position = 0;
        const auto prefill = Clock::now();
        for (Count offset = 0; offset < s.input; offset += cp.n_batch) {
            decode({input.data() + offset, std::min(cp.n_batch, s.input - offset)});
        }
        s.prompt_ms = elapsed(prefill);
        Clock::time_point first{};
        std::vector<Clock::time_point> times;
        std::vector<llama_token> generated;
        std::string first_distribution;
        times.reserve(j.tokens);
        while (s.output < j.tokens) {
            require(!cancelled(c), "Cancelled or runtime budget exceeded.");
            const float* logits = api.llama_get_logits_ith(ctx, -1);
            require(logits, "No output logits.");
            const auto best = std::max_element(logits, logits + api.llama_vocab_n_tokens(vocab));
            require(std::isfinite(*best), "Invalid model output.");
            const auto token = static_cast<llama_token>(best - logits);
            if (api.llama_vocab_is_eog(vocab, token)) break;
            if (j.trial && observer && !s.output) {
                // Strict equivalence for timing promotion. Keep raw logits
                // out of the evidence store and leave dense hashes unchanged.
                const auto n = api.llama_vocab_n_tokens(vocab);
                require(std::all_of(logits, logits + n, [](float x) { return std::isfinite(x); }),
                        "Nonfinite MoE calibration logits.");
                first_distribution = sha256({reinterpret_cast<const char*>(logits), n * sizeof(float)});
            }
            if (j.trial) generated.push_back(token);
#ifdef MIQOS_PROBE
            const LONG index = c.trace.completed;
            require(index >= 0 && index < 3 && s.output < 2048, "Invalid probe token index.");
            c.trace.tokens[index][s.output] = token;
            if (j.probe_options.parity && !s.output)
                std::copy_n(logits, c.trace.parity.vocab, c.trace.parity.first);
#endif
#ifdef MIQOS_HOLDOUT
            if (!j.trial) {
                if (!s.output) std::copy_n(logits, held.vocab, held.logits);
                held.generated[s.output] = token;
            }
#endif
            char piece[4096];
            const auto bytes = api.llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
            require(bytes >= 0 && bytes <= static_cast<int>(sizeof(piece)), "Invalid token encoding.");
            emit(c, {piece, static_cast<size_t>(bytes)});
            times.push_back(Clock::now());
            if (!s.output++) {
                first = Clock::now();
#ifdef MIQOS_HOLDOUT
                if (!j.trial) held.first = holdout::counter();
#endif
                s.first_ms = elapsed(request_start);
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
        if (j.trial) {
            const auto hash = sha256({reinterpret_cast<const char*>(generated.data()),
                                      generated.size() * sizeof(llama_token)});
            const auto signature = observer ? sha256(first_distribution + hash) : hash;
            std::copy(signature.begin(), signature.end(), s.token_hash);
        }
    };
    complete(start);
    s.cuda_compute = InterlockedCompareExchange(&c.pinned_compute, 0, 0) != 0;
    s.cuda_output = InterlockedCompareExchange(&c.pinned_output, 0, 0) != 0;
    s.async_reported = InterlockedCompareExchange(&c.async_used, 0, 0) != 0;
#ifdef MIQOS_PROBE
    if (mapped) sample_view(view, s);
#endif
#ifdef MIQOS_HOLDOUT
    if (!j.trial) held.end = holdout::counter();
    if (!j.trial && !j.direct) {
        auto memory = api.llama_get_memory(ctx);
        require(memory && guard.measure(), "Cannot replay held-out output.");
        api.llama_memory_clear(memory, true);
        for (Count i = 0; i < s.output; ++i) {
            if (i) raw_decode({held.generated + i - 1, 1});
            else for (Count off = 0; off < s.input; off += cp.n_batch)
                raw_decode({held.prompt + off, std::min(cp.n_batch, s.input - off)});
            api.llama_synchronize(ctx);
            const auto* row = api.llama_get_logits_ith(ctx, -1);
            require(row && guard.measure(), "Missing logits or replay pressure.");
            for (unsigned id = 0; id < held.vocab; ++id) {
                require(std::isfinite(row[id]), "Nonfinite direct logit.");
                if (!i) held.error = std::max(held.error, std::abs(row[id] - held.logits[id]));
            }
            ++held.compared;
            if (std::max_element(row, row + held.vocab) - row != held.generated[i]) ++held.mismatches;
        }
    }
#endif
#ifdef MIQOS_PROBE
    auto publish = [&](LONG i, Clock::time_point since) {
        c.trace.requests[i] = {s.input, s.output, s.prompt_ms, s.first_ms, s.generation_ms,
                               elapsed(since), probe::cpu_ms() - cpu};
        InterlockedExchange(&c.trace.completed, i + 1);
    };
    publish(0, start);
    if (j.probe_options.quality) {
        auto memory = api.llama_get_memory(ctx);
        require(memory && guard.measure(), "Cannot start quality replay.");
        api.llama_memory_clear(memory, true);
        if (j.probe_options.parity) {
            // Independent b13361 C entry point and implicit positions/sequence.
            // The audited weights, context settings and budget guard stay identical.
            auto& p = c.trace.parity;
            const auto direct = symbol<int32_t (*)(llama_context*, llama_batch)>(api.llama, "llama_decode");
            for (unsigned i = 0; i < s.output; ++i) {
                require(!cancelled(c), "Cancelled during direct comparison.");
                llama_batch raw{};
                raw.n_tokens = i ? 1 : static_cast<int>(p.count);
                raw.token = i ? &c.trace.tokens[0][i-1] : p.input;
                require(direct(ctx, raw) == 0, "Direct llama.cpp decode failed.");
                api.llama_synchronize(ctx);
                const auto* row = api.llama_get_logits_ith(ctx, -1);
                require(row && !observer->invalid, "Invalid direct logits or routing trace.");
                for (unsigned id = 0; id < p.vocab; ++id) {
                    require(std::isfinite(row[id]) && std::isfinite(p.first[id]), "Nonfinite comparison logits.");
                    if (!i) {
                        p.direct[id] = row[id];
                        p.max_error = std::max(p.max_error, std::abs(row[id] - p.first[id]));
                    }
                }
                ++p.compared;
                if (std::max_element(row, row + p.vocab) - row != c.trace.tokens[0][i]) ++p.mismatches;
            }
            api.llama_memory_clear(memory, true);
            // A graph observer can inhibit backend fusion. Isolate this
            // diagnostic pass from both the direct control and NLL replay.
            require(guard.measure() && !cancelled(c), "Cannot sample expert routes.");
            position = 0;
            observer->capture = &p;
            decode({input.data(), s.input});
            observer->capture = nullptr;
            require(!observer->invalid, "Invalid routing trace.");
            api.llama_memory_clear(memory, true);
        }
        position = 0;
        probe::score(c.trace.quality, {input.data(), s.input}, cp.n_batch, decode, [&]() {
            const auto* values = api.llama_get_logits_ith(ctx, -1);
            require(values, "Missing replay logits.");
            return std::span<const float>(values, static_cast<size_t>(api.llama_vocab_n_tokens(vocab)));
        });
        require(guard.measure(), "Quality replay exceeded budget.");
    }
    for (LONG i = 0; i < 2 && j.probe_options.warm[i][0]; ++i) {
        const auto since = Clock::now();
        cpu = probe::cpu_ms();
        auto memory = api.llama_get_memory(ctx);
        require(memory && guard.measure(), "Cannot start another request.");
        api.llama_memory_clear(memory, true);
        const auto* prompt = j.probe_options.warm[i];
        count = api.llama_tokenize(vocab, prompt, static_cast<int>(std::strlen(prompt)), input.data(),
                                   static_cast<int>(input.size()), true, false);
        require(count > 0 && static_cast<Count>(count) <= j.context - j.tokens, "Invalid warm prompt.");
        s.input = static_cast<Count>(count);
        s.output = 0;
        complete(since);
        publish(i + 1, since);
    }
    if (j.probe_options.idle) {
        for (int n = 0; n < 100; ++n) {
            require(!cancelled(c), "Idle session cancelled.");
            std::this_thread::sleep_for(50ms);
        }
    }
    c.trace.cleanup = probe::now();
#endif
    require(locked.release(), "Failed to release model view lock.");
}

} // namespace

void run_llama(Channel& c) {
    const auto& j = c.job;
    const auto* format = profile(j.cache);
    require(format && (!format->flash || j.settings.flash) &&
            (j.cache == Cache::f16 ||
             (j.target == Target::cuda && j.gpu_cache && j.identity.device == 0x28e0 && j.offload == j.layers + 1) ||
             (j.target == Target::cpu && (j.cache == Cache::q8_f16 || j.cache == Cache::bf16)) ||
             (j.target == Target::vulkan && j.gpu_cache && j.cache == Cache::q8_f16)),
            "Unsupported cache placement or precision.");
    require((j.settings.batch == 128 || j.settings.batch == 64) &&
            (j.settings.micro == 128 || j.settings.micro == 64) && j.settings.micro <= j.settings.batch &&
            (!j.settings.flash || (j.target == Target::cuda && j.gpu_cache &&
                                   j.offload == j.layers + 1)) &&
            j.context && j.context <= 1048576 && j.tokens && j.tokens <= 2048 && j.tokens < j.context &&
            j.threads && j.threads <= 1024 && j.layers && j.layers <= 256 &&
            j.offload <= j.layers + 1 && (j.offload != 0) == j.need.luid.has_value() &&
            (j.need.luid ? j.target == Target::vulkan || j.target == Target::cuda : j.target == Target::cpu) &&
            strnlen_s(c.prompt, std::size(c.prompt)) < std::size(c.prompt) &&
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
#ifdef MIQOS_PROBE
    const auto modules = probe::now();
#endif
    const auto module_start = Clock::now();
    Api api(j, &c.initializing_gpu);
    c.stats.dependency_ms = api.verify_ms;
    c.stats.module_ms = elapsed(module_start);
#ifdef MIQOS_PROBE
    c.trace.verify = api.verify_ms;
    c.trace.modules = probe::now() - modules;
#endif
    const auto block = symbol<decltype(&ggml_blck_size)>(api.base, "ggml_blck_size");
    const auto bytes = symbol<decltype(&ggml_type_size)>(api.base, "ggml_type_size");
    for (const Row row : {format->key, format->value}) {
        const auto type = ggml_precision(row.type);
        require(block(type) == row.elements && bytes(type) == row.bytes,
                "Installed cache layout disagrees with the planned block size.");
    }
    api.llama_log_set([](ggml_log_level level, const char* message, void* user) {
        if (message) {
            auto& channel = *static_cast<Channel*>(user);
            const bool mapped = channel.job.settings.loading == optimization::Loading::mapped;
            if (std::strstr(message, "loading model tensors") &&
                std::strstr(message, mapped ? "(load_mode = mmap)" : "(load_mode = none)"))
                InterlockedExchange(&channel.load_confirmed, 1);
            if (std::strstr(message, "CUDA_Host")) {
                if (std::strstr(message, "compute buffer size")) InterlockedExchange(&channel.pinned_compute, 1);
                if (std::strstr(message, "output buffer size")) InterlockedExchange(&channel.pinned_output, 1);
            }
            if (std::strstr(message, "using async uploads for device"))
                InterlockedExchange(&channel.async_used, 1);
        }
        if (message && std::strstr(message, "llama_kv_cache: size =")) {
            auto& channel = *static_cast<Channel*>(user);
            const auto* pair = profile(channel.job.cache);
            char key[32]{}, value[32]{};
            std::snprintf(key, sizeof(key), "K (%s):", pair->key.name.data());
            std::snprintf(value, sizeof(value), "V (%s):", pair->value.name.data());
            const auto* k = std::strstr(message, "K (");
            const auto* v = std::strstr(message, "V (");
            if (k && v && !_strnicmp(k, key, std::strlen(key)) && !_strnicmp(v, value, std::strlen(value)))
                InterlockedExchange(&channel.cache_confirmed, 1);
        }
        if (message && std::strstr(message, "llama_context: flash_attn") &&
            std::strstr(message, "= enabled"))
            InterlockedExchange(&static_cast<Channel*>(user)->flash_confirmed, 1);
#ifdef MIQOS_PROBE
        if (message && (std::strstr(message, "buffer size") || std::strstr(message, "offloaded ") ||
                        std::strstr(message, "flash_attn") || std::strstr(message, "K ("))) {
            static SRWLOCK evidence = SRWLOCK_INIT;
            AcquireSRWLockExclusive(&evidence);
            auto& dst = static_cast<Channel*>(user)->trace.placement;
            strncat_s(dst, message, _TRUNCATE);
            ReleaseSRWLockExclusive(&evidence);
        }
#endif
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
#ifdef MIQOS_PROBE
    const auto identity = probe::now();
#endif
    // Reuse only the parent's static identity for backend selection.
    // Reconfirm it alongside the worker's own live pre-load budgets.
    std::string pci;
    if (j.need.luid) {
        const auto n = strnlen_s(j.identity.pci, sizeof(j.identity.pci));
        require(n && n < sizeof(j.identity.pci), "Missing GPU identity.");
        pci.assign(j.identity.pci, n);
    }
#ifdef MIQOS_PROBE
    const auto init = probe::now();
    c.trace.identity = init - identity;
#endif
    const auto attach_start = Clock::now();
    if (j.need.luid) InterlockedExchange(&c.initializing_gpu, 1);
    auto device = j.need.luid ? api.select(pci) : nullptr;
    api.llama_backend_init();
    InterlockedExchange(&c.initializing_gpu, 0);
    c.stats.backend_ms = elapsed(attach_start);
    struct Backend {
        Api& api;
        ~Backend() { api.llama_backend_free(); }
    } backend{api};
#ifdef MIQOS_PROBE
    const auto refresh = probe::now();
    c.trace.init = refresh - init;
#endif
    const auto fresh = snapshot(j);
#ifdef MIQOS_PROBE
    const auto guarding = probe::now();
    c.trace.refresh = guarding - refresh;
#endif
    if (fresh.ac_power) c.stats.ac_start = *fresh.ac_power;
    auto target = selected_gpu(fresh, j);
    require(fresh.cpu.physical_cores >= j.threads,
            "Hardware identity changed.");
    Guard guard(c, fresh);
#ifdef MIQOS_PROBE
    c.trace.guard = probe::now() - guarding;
#endif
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
    if (c.stats.view_bytes) {
        require(!model_view(j.file, j.file_bytes).base, "Model view still mapped after unloading.");
        c.stats.released = true;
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
