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
        return generate(hw, m, r, engines, proof, goal, {400, 16});
    }
};

Sample sample(double score) {
    Sample s{10, 10 + score, score, 12, 16, std::string(64, 'a'), mib, 0, 0, mib};
    s.ac_start = s.ac_end = 1;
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
    f.hw.gpu.adapters[0].memory.local = ProcessSegment{mib, 0};
    CHECK(f.space().candidates.empty());
}

void search_policy() {
    Fixture f;
    auto space = f.space();
    int calls = 0;
    Control env{[] { return 1000.; }, [] { return false; }, [&](size_t i, double) {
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
    space.candidates[1].samples[1].output_hash[0] = 'b';
    CHECK(search(space, Mode::instant, {}).selected != 1);
    space = f.space();
    auto short_run = search(space, Mode::quick, env);
    CHECK(short_run.selected == 1 && short_run.attempts <= 7);
    space = f.space();
    env.measure = [](size_t i, double) {return Trial{sample(i ? 99 : 100)};};
    auto tie = search(space, Mode::quick, env);
    CHECK(tie.selected == 0 || space.candidates[tie.selected].plan.allocation.host_bytes <
                               space.candidates[0].plan.allocation.host_bytes);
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
    for (auto& c : space.candidates) c.samples.assign(3, sample(100));
    space.candidates[1].samples = {sample(30),sample(40),sample(200)};
    CHECK(search(space, Mode::instant, {}).selected != 1);
    space.candidates[1].samples = {sample(30),sample(40),sample(69)};
    CHECK(search(space, Mode::instant, {}).selected == 1);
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
    CHECK(acceptable(c, s, 16));
    s.historical = true;
    CHECK(!acceptable(c, s, 16));
    c.plan.key.power.gpu_limit_mw = 80000;
    s.max_limit = s.min_limit = 80000;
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
}

int main() {
    try {
        generation();
        forecasts();
        search_policy();
        evidence();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
