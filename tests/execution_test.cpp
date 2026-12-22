#include "session.hpp"
#ifdef MIQOS_TEST_HISTORY
#include "tuning.hpp"
#endif
#include "planning_fixture.hpp"

#include <iostream>
#include <thread>

namespace {
using namespace miqos;
using namespace miqos::execution;
using namespace planning_fixture;
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

int simulated_worker(const wchar_t* number) {
    auto mapping = reinterpret_cast<HANDLE>(std::stoull(number));
    auto* c = static_cast<Channel*>(MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, sizeof(Channel)));
    if (!c) return 9;
    switch (c->job.tokens) {
    case 1:
        if (std::string_view(c->prompt) != R"(" & echo test | < > %PATH%)") return 10;
        emit(*c, "start\x1b\n");
        Sleep(30);
        emit(*c, "end");
        c->complete = true;
        break;
    case 2: ExitProcess(0xc0000005);
    case 3:
        while (!cancelled(*c)) Sleep(2);
        return 2;
    case 4: Sleep(30000); break;
    case 5: c->written = sizeof(c->stream) + 1; break;
    case 8: c->unavailable = true; return 1;
    case 9: c->unavailable = true; emit(*c, "started"); return 1;
    case 10: strcpy_s(c->error, "Allocation failed"); return 1;
    case 11: case 12: case 13:
        InterlockedExchange(&c->initializing_gpu, 1);
        if (c->job.tokens == 12) ExitProcess(EXCEPTION_ACCESS_VIOLATION);
        if (c->job.tokens == 13) emit(*c, "started");
        return 1;
    case 6: c->reduced_gpu_cap = 100 * mib; return 1;
    case 7: c->reduced_gpu_cap = 100 * mib; emit(*c, "started"); return 1;
    }
    UnmapViewOfFile(c);
    return 0;
}

void placement_audit() {
    auto hw = machine();
    auto proof = add_gpu(hw);
    proof.target = Target::cuda;
    auto m = model(true);
    auto r = request();
    r.require_gpu = true;
    r.exact_gpu_blocks = 3;
    r.exact_cpu_expert_blocks = 2;
    const auto plans = [&] { return recommend(hw, {&m, 1}, r, default_registry(), {&proof, 1}); };
    auto result = plans();
    CHECK(result.plans.size() == 1);
    const auto& p = result.plans.front();
    validate(p, r, 16);
    const auto spec = static_placement(p);
    CHECK(spec && spec->cpu_patterns.size() == 1 && spec->n_gpu_layers == 4);
    std::vector<moe::Weight> expected;
    for (const auto& t : m.info.tensors) expected.push_back(moe::weight(t));
    const moe::Manifest manifest{static_cast<Count>(expected.size()), 2,
                                 p.costs.host_weights, p.costs.device_weights};
    for (int fault = 0; fault < 6; ++fault) {
        moe::Evidence e{};
        auto plan = manifest;
        if (fault == 5) plan.host++;
        moe::Audit audit(expected, plan, 4, 4, e);
        for (const auto& w : expected) {
            const std::string_view n(w.name);
            const bool override = n.starts_with("blk.1.") && n.ends_with("_exps.weight");
            const bool gpu = !n.starts_with("blk.0.") && n != "token_embd.weight" && (!override || fault == 1);
            if (fault == 2 && override) continue;
            audit.observe(n, &w, w.type, w.bytes + (fault == 3 && override), gpu, gpu ? "CUDA0" : "CPU");
            if (fault == 4 && override) audit.observe(n, &e, w.type, w.bytes, gpu, "CPU");
        }
        CHECK(audit.complete() == (fault == 0));
        if (!fault) CHECK(e.gpu_blocks == 3 && e.host[moe::routed] == 6 && e.device[moe::routed] == 6);
    }
    auto unsupported = p;
    unsupported.target = Target::vulkan;
    unsupported.key.backend = "llama.cpp Vulkan";
    bool rejected = false;
    try { validate(unsupported, r, 16); } catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);
    r.exact_cpu_expert_blocks = 0;
    CHECK(plans().plans.empty());
    r.exact_cpu_expert_blocks = 2;
    r.limits.gpu.cap_bytes = mib;
    CHECK(plans().plans.empty());
    r = request();
    r.require_gpu = true;
    r.max_gpu_blocks = 2;
    CHECK(plans().plans.front().key.gpu_layers <= 2);
    m.info.active_experts = 0;
    CHECK(plans().plans.empty());
}

void policy() {
    const auto h = machine();
    const auto m = model();
    auto r = request();
    const auto plans = recommend(h, {&m, 1}, r, default_registry());
    CHECK(!plans.plans.empty());
    auto p = plans.plans.front();
    validate(p, r, 16);
    const auto rejected = [&](Plan bad, Count tokens = 16) {
        try { validate(bad, r, tokens); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    CHECK(rejected(p, 0) && rejected(p, p.key.context));
    auto bad = p;
    bad.key.build = "unknown";
    CHECK(rejected(bad));
    bad = p;
    bad.key.cache = "Q4_0";
    CHECK(rejected(bad));
    bad.key.cache = "Q8_0 keys / FP16 values";
    bad.key.technique = "quantized keys";
    CHECK(rejected(bad));
    r.advanced = true;
    validate(bad, r, 16);
    r.priority = Priority::quality;
    CHECK(rejected(bad));
    r.priority = Priority::speed;
    r.fixed_cache = Cache::q4;
    CHECK(rejected(bad) && rejected(p));
    bad.key.cache = "Q4_0";
    bad.key.technique = "Flash Attention";
    CHECK(rejected(bad));
    r.fixed_cache.reset();
    r.advanced = false;
    bad = p;
    bad.key.output_on_device = true;
    CHECK(rejected(bad));
    bad = p;
    bad.moe = true;
    CHECK(rejected(bad));
    bad = p;
    bad.key.sequences = 2;
    CHECK(rejected(bad));
    bad = p;
    bad.key.cache_on_device = true;
    CHECK(rejected(bad));
    r.task = Task::completion;
    CHECK(recommend(h, {&m, 1}, r, default_registry()).plans.empty());
}

void identity() {
    auto hw = machine();
    auto gpu = add_gpu(hw);
    MemoryRequest need{0, 0, 0, gpu.luid};
    auto rejected = [&] {
        try { (void)identify(hw, need); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    CHECK(rejected());
    hw.gpu.adapters.front().pci_address = "01:00.0";
    auto id = identify(hw, need);
#ifdef MIQOS_TEST_HISTORY
    const auto key = operating_identity(hw);
    auto changed = hw;
    changed.gpu.adapters.front().driver_version = 123;
    CHECK(operating_identity(changed) != key);
    changed = hw;
    changed.gpu.adapters.front().telemetry.enforced_mw = 55000;
    changed.gpu.adapters.front().telemetry.temperature_deci_c = 630;
    CHECK(operating_identity(changed) == key);
    auto& g = changed.gpu.adapters.front();
    g.driver_version = 123;
    opt::Candidate candidate{};
    candidate.plan.key.luid = g.adapter_luid;
    candidate.plan.key.context = 128;
    candidate.plan.key.power.ac = true;
    opt::Sample s{10, 20, 10, 6, 8, std::string(64, 'a'), mib, mib, 0, mib};
    s.prompt_ms = 1;
    s.ac_start = s.ac_end = 1;
    s.min_limit = s.max_limit = 56000;
    s.peak_temp = 655;
    auto policy = [&] { return classify(candidate, s, 8, changed, 56000, 605); };
    CHECK(policy() == Evidence::strict);
    g.telemetry.enforced_mw = 51000;
    CHECK(policy() == Evidence::forecast);
    g.telemetry.enforced_mw = 42000;
    CHECK(policy() == Evidence::power);
    g.telemetry.enforced_mw = 56000;
    g.telemetry.temperature_deci_c = 710;
    CHECK(policy() == Evidence::thermal);
    g.telemetry.temperature_deci_c.reset();
    CHECK(policy() == Evidence::telemetry);
    s.min_limit = 48000;
    CHECK(policy() == Evidence::invalid);
    changed = hw;
    changed.ac_power = false;
    CHECK(operating_identity(changed) != key);
#endif
    hw.ram.available_bytes = 0;
    hw.gpu.adapters.front().memory = {};
#ifdef MIQOS_TEST_HISTORY
    CHECK(operating_identity(hw) == key);
#endif
    CHECK(id == identify(hw, need));
    CHECK(!budget_resources(hw, request().limits).fits(need));
    hw.gpu.adapters.front().device_id++;
    CHECK(id != identify(hw, need));
    hw.gpu.discovery_complete = false;
    CHECK(rejected());
    hw.gpu.discovery_complete = true;
    add_gpu(hw);
    hw.gpu.adapters.back().pci_address = "01:00.0";
    CHECK(rejected());
    hw.gpu.adapters.back().pci_address = "02:00.0";
    hw.gpu.adapters.back().adapter_luid = gpu.luid;
    CHECK(rejected());
}

void isolation(const wchar_t* file_name) {
    auto file = own(CreateFileW(file_name, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
    CHECK(digest(file.get()) == digest(file.get()));
    Launch j{};
    j.file = file.get();
    j.ram.allowed_bytes = j.policy.ram.cap_bytes = 256 * mib;
    j.prompt = R"(" & echo test | < > %PATH%)";
    j.tokens = 1;
    std::ostringstream text;
    auto* original = std::cout.rdbuf(text.rdbuf());
    const auto code = supervise(j, {});
    std::cout.rdbuf(original);
    CHECK(!code && text.str().starts_with("start\nend"));
    j.tokens = 2;
    CHECK(supervise(j, {}) != 0);
    for (auto mode : {3u, 4u}) {
        std::stop_source source;
        std::jthread cancel([&] { Sleep(80); source.request_stop(); });
        j.tokens = mode;
        auto start = GetTickCount64();
        CHECK(supervise(j, source.get_token()) != 0);
        CHECK(GetTickCount64() - start < 8000);
    }
    j.tokens = 5;
    {
        auto start = std::chrono::steady_clock::now();
        Observation trial{start + std::chrono::milliseconds(100), {}};
        j.tokens = 4;
        CHECK(supervise(j, {}, nullptr, &trial) && trial.expired);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(3));
        j.tokens = 5;
    }
    bool rejected = false;
    try { supervise(j, {}); } catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);
    j.tokens = 0;
    CHECK(supervise(j, {}) != 0); // zero exit without completion is a failure
    j.tokens = 1;
    CHECK(supervise(j, {}) == 0); // launch again after crash and forced termination
    // The supervisor can authorize one copy replan only for an
    // unavailable optional capability, never after output or allocation failure.
    bool unavailable = false;
    j.tokens = 8;
    CHECK(supervise(j, {}, nullptr, nullptr, false, &unavailable) && !unavailable);
    j.settings.loading = optimization::Loading::mapped;
    CHECK(supervise(j, {}, nullptr, nullptr, false, &unavailable) && unavailable);
    unavailable = false;
    for (auto failure : {9u, 10u}) {
        j.tokens = failure;
        CHECK(supervise(j, {}, nullptr, nullptr, false, &unavailable) && !unavailable);
    }
    j.settings.loading = optimization::Loading::copy;
    j.tokens = 1;
    CHECK(supervise(j, {}) == 0);
    j.need = {0, 120 * mib, 0, 1};
    j.offload = 4;
    bool init_failure = false;
    for (auto failure : {11u, 12u, 13u, 2u, 10u}) {
        j.tokens = failure;
        CHECK(supervise(j, {}, nullptr, nullptr, false, nullptr, &init_failure));
        CHECK(init_failure == (failure == 11 || failure == 12));
    }
    j.tokens = 6;
    Bytes reduced{};
    CHECK(supervise(j, {}, &reduced) && reduced == 100 * mib);
    reduced = 0;
    j.tokens = 7;
    CHECK(supervise(j, {}, &reduced) && !reduced);
    j.tokens = 6;
    j.offload = 2;
    CHECK(supervise(j, {}, &reduced) && !reduced);
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc == 3 && std::wstring_view(argv[1]) == L"--worker") return simulated_worker(argv[2]);
        if (argc == 3 && std::wstring_view(argv[1]) == L"--vendor-snapshot") return 3;
        auto hw = machine();
        add_gpu(hw);
        auto& gpu = hw.gpu.adapters.back();
        const auto budget = gpu.memory.local->budget_bytes;
        const auto warnings = gpu.memory.warnings.size();
        parent_telemetry(hw.gpu);
        CHECK(gpu.memory.warnings.size() == warnings+1 && !gpu.memory.nvml && gpu.memory.local->budget_bytes == budget);
        policy();
        placement_audit();
        identity();
        isolation(argv[0]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
