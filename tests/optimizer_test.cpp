#include "optimizer.hpp"
#include "planning_fixture.hpp"
#include <iostream>

using namespace miqos::optimization;
using namespace planning_fixture;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

namespace {
struct Fixture {
    HardwareProfile hw = machine();
    Model m = model();
    Request r = request();
    Registry engines = default_registry();
    std::vector<Acceleration> proof;
    Fixture() {
        hw.platform = Platform::mobile;
        hw.ac_power = true;
        hw.cpu.core_classes = {{0,4},{1,4}};
        hw.cpu.core_masks = {{0,240},{1,15}};
    }
    Space space(Goal goal = Goal::generation) {
        return generate(hw, m, r, engines, proof, goal, {400, 16, 100000});
    }
};

Sample sample(double score) {
    Sample s{10, 10 + score, score, 12, 16, std::string(64, 'a'), mib, 0, 0, mib};
    s.ac_start = s.ac_end = 1;
    s.prompt_ms = 4;
    return s;
}

void generation() {
    Fixture f;
    auto a = f.space(), b = f.space();
    CHECK(a.candidates.size() >= 4 && a.candidates.size() == b.candidates.size());
    bool pinned = false;
    for (size_t i = 0; i < a.candidates.size(); ++i) {
        const auto& c = a.candidates[i];
        CHECK(c.plan.key == b.candidates[i].plan.key && c.settings == b.candidates[i].settings);
        CHECK(c.plan.key.threads <= 7 && c.plan.key.context == f.r.context);
        if (c.settings.affinity) pinned = true;
    }
    CHECK(pinned);
    f.r.reserve_cores = 6;
    for (const auto& c : f.space().candidates) CHECK(c.plan.key.threads <= 2);
    f.r.preferred_context = 6137;
    CHECK(f.space(Goal::context).candidates.front().plan.key.context == 6137);
    f.r.preferred_context = 512;
    CHECK(f.space().candidates.empty());
    f.r = request();
    f.r.min_weight_bits = 16;
    CHECK(f.space().candidates.empty());
    f.r = request();
    f.r.validated_only = true;
    CHECK(f.space().candidates.empty());
    f.r = request();
    f.r.require_gpu = true;
    CHECK(f.space().candidates.empty());
    f.proof.push_back(add_gpu(f.hw));
    auto gpu = f.space();
    CHECK(!gpu.candidates.empty());
    // Full offload still needs submission and sampling on the host.
    const auto& seed = gpu.candidates.front().plan.key;
    CHECK(seed.gpu_layers == seed.layers && seed.threads > 1);
    f.r.reserve_cores = f.hw.cpu.physical_cores - 1;
    CHECK(f.space().candidates.front().plan.key.threads == 1);
    f.r.reserve_cores = 0;
    for (const auto& c : gpu.candidates) CHECK(c.plan.target == Target::vulkan);
    f.r.max_gpu_blocks = 2;
    auto partial = f.space();
    CHECK(!partial.candidates.empty());
    for (const auto& c : partial.candidates)
        CHECK(c.plan.key.gpu_layers <= 2 && c.plan.key.output_on_device && c.plan.allocation.non_local_bytes);
    f.hw.gpu.adapters[0].kind = GpuKind::integrated;
    auto integrated = f.space();
    CHECK(!integrated.candidates.empty());
    for (const auto& c : integrated.candidates)
        CHECK(c.plan.integrated && !c.plan.allocation.non_local_bytes);
    f.r.limits.ram.reserve_bytes = f.hw.ram.available_bytes;
    CHECK(f.space().candidates.empty());
    f.r = request();
    f.r.limits.ram.cap_bytes = 0;
    CHECK(f.space().candidates.empty());
}

void cache_and_capacity() {
    DenseCache q{28,28,4,128,128,4096,1,28};
    const auto half = cache_storage(q, Cache::f16);
    CHECK(half && half->device == 224*mib && !half->tables);
    CHECK(cache_storage(q, Cache::bf16)->device == half->device);
    auto mixed = cache_storage(q, Cache::q8_q4);
    CHECK(mixed && mixed->keys == 119*mib/2 && mixed->values == 63*mib/2);
    CHECK(mixed->device == 91*mib && mixed->device_rotation == 2293760 && mixed->tables == 81920);
    q.device_layers = 20;
    const auto split = cache_storage(q, Cache::q4);
    CHECK(split && split->host == 18*mib && split->device == 45*mib && split->host_rotation == 655360);
    DenseCache multi{3,8,1,64,32,257,2,0};
    const auto mq = cache_storage(multi, Cache::q8_f16);
    CHECK(mq && mq->cells == 1024 && mq->host == 3*1024*(68+64) && mq->tables == 16384);
    CHECK(!cache_storage(multi, Cache::q8)); // unequal head sizes outside verified FA
    multi.key_width = 48;
    CHECK(!cache_storage(multi, Cache::q8_f16));
    multi.kv_heads = 3;
    CHECK(!cache_storage(multi, Cache::f16));
    q.context = UINT64_MAX;
    CHECK(!cache_storage(q, Cache::f16));
    q.context = 4096;
    q.layers = UINT64_MAX;
    CHECK(!cache_storage(q, Cache::q8));
    CHECK(!cache_storage(q, static_cast<Cache>(99)));

    Fixture f;
    f.m.info.attention.context = 131072;
    for (Count length = 4096; length <= 131072; length *= 2) {
        f.r.preferred_context = length;
        CHECK(f.space(Goal::context).candidates.front().plan.key.context == length);
    }
    f.r.commit_limit = 480*mib;
    const auto initial = f.space(Goal::context);
    CHECK(!initial.candidates.empty());
    const auto maximum = initial.candidates.front().plan.key.context;
    CHECK(maximum < 131072 && maximum % 256 == 0);
    f.r.auto_cache = true;
    const auto more = f.space(Goal::context);
    CHECK(more.candidates.front().plan.key.context > maximum && more.candidates.front().plan.advanced);
    f.r.priority = Priority::quality;
    CHECK(f.space(Goal::context).candidates.front().plan.key.context == maximum);
    f.r.fixed_cache = Cache::q8_f16;
    CHECK(f.space().candidates.empty());
    f.r.priority = Priority::speed;
    f.r.fixed_cache = Cache::q4;
    CHECK(f.space().candidates.empty()); // CPU evidence missing
    f.r.fixed_cache.reset();
    f.r.commit_limit = 1;
    CHECK(f.space().candidates.empty());

    Fixture g;
    g.proof.push_back(add_gpu(g.hw));
    g.r.require_gpu = g.r.auto_cache = true;
    g.r.fixed_cache = Cache::q8;
    CHECK(g.space().candidates.empty());
    g.proof.front().techniques.push_back({"b13361","Flash Attention","Q8_0","llama"});
    auto compressed = g.space();
    CHECK(!compressed.candidates.empty() && compressed.candidates.front().settings.flash);
    g.hw.gpu.adapters.front().memory.local->budget_bytes = mib;
    CHECK(g.space().candidates.empty());
}

void memory_strategies() {
    Fixture f;
    for (auto& b : f.engines.backends) b.tune_loading = true;
    auto space = f.space();
    CHECK(space.candidates.size() >= 2);
    auto& first = space.candidates[0];
    auto& alt = space.candidates[1];
    CHECK(first.settings.loading == Loading::copy && alt.settings.loading == Loading::mapped);
    CHECK(first.plan.key == alt.plan.key && search(space, Mode::instant, {}).selected == 0);
    first.samples.assign(3, sample(120));
    alt.samples.assign(3, sample(90));
    CHECK(search(space, Mode::instant, {}).selected == 1);
    alt.samples[0].output_hash[0] = 'b';
    CHECK(search(space, Mode::instant, {}).selected == 0);
    alt.samples[0] = sample(90);
    alt.failed = true;
    CHECK(search(space, Mode::instant, {}).selected == 0);
    auto p = first.plan;
    CHECK(!loading_need(p, Loading::pageable));
    CHECK(!lock_allowed(1,0,mib,2*mib) && !lock_allowed(mib,mib,mib,8*mib));
    CHECK(!lock_allowed(mib,33*mib,4*mib,8*mib) && lock_allowed(mib,mib,4*mib,8*mib));
    p.target = Target::cuda;
    p.key.luid = 1;
    CHECK(loading_need(p, Loading::pageable));
    p.file_bytes = 64*mib+1;
    p.costs.host_weights = 4*mib;
    p.allocation = *p.costs.allocation(1);
    const auto view = loading_need(p, Loading::mapped);
    CHECK(view && view->host_bytes == p.allocation.host_bytes + 60*mib + 65536);
    CHECK(view->non_local_bytes == p.allocation.non_local_bytes && view->local_bytes == p.allocation.local_bytes);
    p.allocation.host_bytes = view->host_bytes + mib;
    CHECK(loading_need(p, Loading::mapped)->host_bytes == p.allocation.host_bytes);
    p.file_bytes = UINT64_MAX;
    CHECK(!loading_need(p, Loading::mapped));
    p.file_bytes.reset();
    CHECK(!loading_need(p, Loading::mapped));
    p.target = Target::vulkan;
    CHECK(!loading_need(p, Loading::pageable));
    f.hw.ram.available_bytes = mib;
    CHECK(f.space().candidates.empty());
}

void forecasts() {
    Fixture f;
    f.hw.cpu.physical_cores = 18;
    f.hw.cpu.logical_processors = 24;
    f.hw.cpu.core_classes = {{0,12},{3,6}};
    f.hw.cpu.core_masks.clear();
    for (auto& b : f.engines.backends) b.tune_batch = true;
    auto space = f.space();
    CHECK(space.candidates.front().plan.key.threads == 6);
    for (size_t i = 1; i < 3; ++i) {
        CHECK(space.candidates[i].settings == Settings{});
        CHECK(space.candidates[i].plan.key.threads != space.candidates[0].plan.key.threads);
    }
    f.r.require_gpu = true;
    auto vk = add_gpu(f.hw);
    auto cu = vk;
    cu.target = Target::cuda;
    f.proof = {vk, cu};
    // Loading variants must not crowd a different API out of the
    // bounded calibration prefix.
    for (auto& engine : f.engines.backends) engine.tune_loading = true;
    f.r.require_gpu = false;
    auto all = f.space(Goal::first);
    CHECK(all.candidates.size() >= 3);
    for (auto target : {Target::cpu, Target::cuda, Target::vulkan})
        CHECK(std::any_of(all.candidates.begin(), all.candidates.begin()+3,
                          [=](const auto& c) { return c.plan.target == target; }));
    auto pick = [&](Target target) {
        return *std::find_if(all.candidates.begin(), all.candidates.end(),
                             [=](const auto& c) { return c.plan.target == target; });
    };
    auto cuda = pick(Target::cuda), cpu = pick(Target::cpu), other = pick(Target::vulkan);
    CHECK(backend_fallback(cuda, cpu, f.r) && backend_fallback(cuda, other, f.r));
    CHECK(!backend_fallback(cuda, cuda, f.r));
    f.r.validated_only = true;
    CHECK(!backend_fallback(cuda, cpu, f.r));
    f.r.validated_only = false;
    CHECK(backend_fallback(cpu, cuda, f.r));
    auto degraded = cpu;
    degraded.settings.loading = Loading::mapped;
    CHECK(!backend_fallback(cuda, degraded, f.r));
    degraded = cpu;
    degraded.plan.key.model_revision += "changed";
    CHECK(!backend_fallback(cuda, degraded, f.r));
    ++other.plan.key.context;
    CHECK(!backend_fallback(cuda, other, f.r));
    --other.plan.key.context;
    other.failed = true;
    CHECK(!backend_fallback(cuda, other, f.r));
    cuda.plan.moe = true;
    CHECK(!backend_fallback(cuda, cpu, f.r));
    cuda.plan.moe = false;
    cuda.plan.advanced = true;
    CHECK(!backend_fallback(cuda, cpu, f.r));
    cuda.plan.advanced = false;
    f.r.require_gpu = true;
    CHECK(!backend_fallback(cuda, cpu, f.r));
    auto gpu = f.space(Goal::first);
    CHECK(gpu.candidates.size() >= 3);
    CHECK(gpu.candidates[0].plan.target != gpu.candidates[1].plan.target);
    CHECK(gpu.candidates[0].prediction != gpu.candidates[1].prediction);
    auto p = gpu.candidates[0].plan;
    auto a = predict(f.hw, p, {200, 32});
    auto b = predict(f.hw, p, {200, 32, 1, true});
    CHECK(a.init > 0 && a.load > 0 && a.prompt > 0 && a.first > b.first);
    CHECK(std::abs(a.total - a.first - 31 * a.interval) < 1e-6);
    CHECK(predict(f.hw, p, {2000, 32}).prompt > a.prompt);
    CHECK(predict(f.hw, p, {200, 256}).total > a.total);
    // Same abstract device, two APIs. Package startup and batched
    // prompt capacity can favor different engines.
    auto vk_plan = p;
    vk_plan.target = Target::vulkan;
    vk_plan.dependency_download = 20 * mib;
    vk_plan.costs.device_weights = 1024 * mib;
    auto compute_plan = vk_plan;
    compute_plan.target = Target::cuda;
    compute_plan.dependency_download = 500 * mib;
    CHECK(predict(f.hw, vk_plan, {12, 4}).first < predict(f.hw, compute_plan, {12, 4}).first);
    CHECK(predict(f.hw, vk_plan, {6000, 4}).prompt > predict(f.hw, compute_plan, {6000, 4}).prompt);
    auto calibrated = vk_plan;
    calibrated.measured = Calibration{};
    calibrated.measured->median_first_token_us = 120000;
    calibrated.measured->median_completion_us = 450000;
    CHECK(predict(f.hw, calibrated, {12, 4}).total == 450);
    CHECK(predict(f.hw, calibrated, {12, 4, 1, true}).total != 450);
    f.hw.gpu.adapters[0].memory.local = ProcessSegment{mib, 0};
    CHECK(f.space().candidates.empty());
}

void search_policy() {
    Fixture f;
    auto space = f.space();
    int calls = 0;
    Control env{[] { return 10000.; }, [] { return false; }, [&](size_t i, double) {
        ++calls;
        return Trial{sample(i == 1 ? 60 : 100)};
    }};
    CHECK(search(space, Mode::instant, {}).selected == 0 && !calls);
    CHECK(search(space, Mode::deep, {[] {return 0.;}, env.cancelled, {}}).stop == Stop::deadline);
    CHECK(search(space, Mode::quick, {env.remaining, [] {return true;}, {}}).stop == Stop::cancelled);
    auto interrupted = env;
    interrupted.cancelled = [&] {return calls == 2;};
    CHECK(search(space, Mode::deep, interrupted).stop == Stop::cancelled);
    const auto best = search(space, Mode::deep, env);
    CHECK(best.selected == 1 && best.reused == 2 && best.current && calls <= 18);
    for (auto& c : space.candidates) for (auto& s : c.samples) s.historical = true;
    auto cached = search(space, Mode::instant, {});
    CHECK(cached.selected == 1 && cached.historical && !cached.current);
    auto winner = space.candidates[1], base = space.candidates[0];
    winner.plan.moe = base.plan.moe = true;
    CHECK(can_revert_moe(winner, base, space.tokens));
    base.failed = true;
    CHECK(!can_revert_moe(winner, base, space.tokens));
    base.failed = false;
    base.samples[1].output_hash[0] = 'b';
    CHECK(!can_revert_moe(winner, base, space.tokens));
    base.samples.clear();
    CHECK(!can_revert_moe(winner, base, space.tokens));
    space.candidates[1].samples[1].output_hash[0] = 'b';
    CHECK(search(space, Mode::instant, {}).selected != 1);
    space = f.space();
    auto short_run = search(space, Mode::quick, env);
    CHECK(short_run.selected == 1 && short_run.attempts <= 7);
    space = f.space();
    env.measure = [](size_t i, double) {return Trial{sample(i ? 99 : 100)};};
    auto tie = search(space, Mode::quick, env);
    CHECK(tie.selected == 0);
    space = f.space();
    env.measure = [](size_t, double) {return Trial{{}, Stop::failure};};
    CHECK(search(space, Mode::deep, env).stop == Stop::failure);
    space = f.space();
    env.measure = [](size_t i, double) {
        auto s = sample(10);
        if (i) s.output_hash[0] = 'b';
        return Trial{s};
    };
    CHECK(search(space, Mode::deep, env).stop == Stop::conditions);
    space = f.space();
    for (auto& c : space.candidates) c.plan.moe = true;
    auto mismatch = search(space, Mode::deep, env);
    CHECK(mismatch.selected == 0 && mismatch.invalid && !mismatch.retries && space.candidates[1].failed);
    space = f.space();
    for (auto& c : space.candidates) c.samples.assign(3, sample(100));
    space.candidates[1].samples = {sample(30),sample(40),sample(200)};
    CHECK(search(space, Mode::instant, {}).selected != 1);
    space.candidates[1].samples = {sample(30),sample(40),sample(69)};
    CHECK(search(space, Mode::instant, {}).selected == 1);
    space.candidates[1].samples = {sample(83),sample(84),sample(96)};
    CHECK(search(space, Mode::instant, {}).selected == 0); // even a large median gain needs separation
    CHECK(regret(Goal::generation, 90, 100) == 10 && regret(Goal::latency, 110, 100) == 10);
    CHECK(cost(space.candidates[0], sample(10), Goal::first) == 10);
    CHECK(cost(space.candidates[0], sample(10), Goal::responsive) > 20);
    CHECK(cost(space.candidates[0], sample(10), Goal::efficiency) > 20);
    space = f.space();
    for (auto& c : space.candidates) c.samples.assign(3, sample(100));
    space.candidates[1].samples.assign(3, sample(30));
    for (auto& s : space.candidates[1].samples) { s.first_ms = 20; s.total_ms = 50; }
    space.goal = Goal::generation;
    CHECK(search(space, Mode::instant, {}).selected == 1);
    space.goal = Goal::first;
    CHECK(search(space, Mode::instant, {}).selected != 1);
}

void evidence() {
    Fixture f;
    f.r.require_gpu = true;
    f.proof.push_back(add_gpu(f.hw));
    auto c = f.space().candidates.front();
    auto s = sample(20);
    s.local = mib;
    CHECK(!acceptable(c, s, 16)); // cannot establish a GPU operating point
    s.historical = true;
    CHECK(!acceptable(c, s, 16));
    c.plan.key.power.gpu_limit_mw = 80000;
    s.max_limit = s.min_limit = 80000;
    s.peak_temp = 550;
    CHECK(acceptable(c, s, 16));
    s.min_limit = 55000;
    CHECK(!acceptable(c, s, 16));
    s.min_limit = 80000;
    s.ac_end = 0;
    CHECK(!acceptable(c, s, 16));
    s.ac_end = 1;
    s.peak_temp = 800;
    CHECK(!acceptable(c, s, 16));
    s.peak_temp = 600;
    s.output_hash = "bad";
    CHECK(!acceptable(c, s, 16));
}

void adaptation() {
    Fixture f;
    auto space = f.space();
    Control env{[] { return 20000.; }, [] { return false; }, [](size_t i, double) {
        return Trial{sample(i ? 50 : 100)};
    }};
    space.work.requests = 1;
    CHECK(!needs_new_history(space, Mode::quick, 30000));
    auto once = search(space, Mode::quick, env);
    CHECK(!once.attempts && once.stop == Stop::cost);
    space.work.force_calibration = true;
    CHECK(!needs_new_history(space, Mode::quick, 30000));
    CHECK(needs_new_history(space, Mode::deep, 30000));
    CHECK(!needs_new_history(space, Mode::deep, 1));
    CHECK(search(space, Mode::deep, env).selected == 1);
    space = f.space();
    space.work.lookup_ms = 1e6;
    CHECK(!needs_new_history(space, Mode::quick, 30000));
    CHECK(search(space, Mode::deep, env).stop == Stop::cost);
    space.work.lookup_ms = 0;
    space.candidates[0].trial_floor_ms = 1e6;
    CHECK(search(space, Mode::deep, env).stop == Stop::budget);
    space = f.space();
    auto expensive = env;
    expensive.spent = [] { return 1e9; };
    CHECK(search(space, Mode::deep, expensive).stop == Stop::cost);
    space.work.requests = 100000;
    CHECK(needs_new_history(space, Mode::quick, 30000));
    CHECK(!needs_new_history(space, Mode::quick, 1));
    auto brief = env;
    brief.remaining = [] { return 10.; };
    CHECK(search(space, Mode::quick, brief).stop == Stop::budget);
    auto measured = search(space, Mode::quick, env);
    CHECK(measured.selected && measured.saving_ms > 0);
    auto verified = measured.selected;
    for (auto& c : space.candidates) for (auto& s : c.samples) s.historical = true;
    auto stopped = search(space, Mode::deep, brief);
    CHECK(stopped.selected == verified && stopped.historical && !stopped.attempts);
    for (auto& c : space.candidates) c.samples.assign(3, sample(100));
    for (auto& s : space.candidates[1].samples) s.prompt_ms = 1;
    space.goal = Goal::prefill;
    CHECK(search(space, Mode::instant, {}).selected == 1);
    CHECK(!search(space, Mode::deep, env).attempts);
    space.work.resident = true;
    CHECK(!search(space, Mode::instant, {}).reused);
    space = f.space();
    env.measure = [](size_t, double) { return Trial{{}, Stop::resources}; };
    CHECK(search(space, Mode::quick, env).stop == Stop::resources);
    space = f.space();
    env.measure = [](size_t i, double) {
        return i == 1 ? Trial{{}, Stop::failure} : Trial{sample(i ? 50 : 100)};
    };
    auto failed = search(space, Mode::deep, env);
    CHECK(failed.failures == 1 && space.candidates[1].failed && failed.selected != 1);

    f.r.require_gpu = true;
    auto gpu = add_gpu(f.hw);
    f.proof.push_back(gpu);
    gpu.target = Target::cuda;
    f.proof.push_back(gpu);
    space = f.space();
    CHECK(!search(space, Mode::quick, env).attempts);
    f.hw.gpu.adapters.front().telemetry.enforced_mw = 90000;
    space = f.space();
    std::vector<size_t> visits;
    Count stored{};
    env.record = [&](const Candidate&, const Sample& s) {
        CHECK(s.min_limit == 90000);
        ++stored;
    };
    env.measure = [&](size_t i, double) {
        visits.push_back(i);
        auto s = sample(i ? 50 : 100);
        s.peak_temp = 550;
        s.local = mib;
        s.min_limit = s.max_limit = 90000;
        if (visits.size() == 1) s.min_limit = 70000;
        return Trial{s};
    };
    auto retry = search(space, Mode::quick, env);
    CHECK(retry.attempts <= 7 && retry.invalid == 1 && retry.retries == 1);
    CHECK(visits[0] == 0 && visits[1] == 1 && space.candidates[0].plan.target != space.candidates[1].plan.target);
    CHECK(retry.selected == 1 && !space.candidates[0].failed);
    CHECK(stored == 6);
    space = f.space();
    env.measure = [](size_t, double) { return Trial{sample(100), Stop::conditions}; };
    auto unstable = search(space, Mode::deep, env);
    CHECK(!unstable.selected && unstable.attempts == 2 && unstable.invalid == 2 && !unstable.failures);
    for (size_t i = 0; i < 2; ++i) {
        auto s = sample(i ? 50 : 100);
        s.peak_temp = 550;
        s.local = mib;
        s.min_limit = s.max_limit = i ? 88000 : 91000;
        space.candidates[i].samples.assign(3, s);
    }
    CHECK(!search(space, Mode::instant, {}).selected); // disjoint, even inside 5%
}
}

int main() {
    try {
        generation();
        cache_and_capacity();
        memory_strategies();
        forecasts();
        search_policy();
        evidence();
        adaptation();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
