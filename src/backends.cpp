#include "packages.hpp"

namespace miqos::planning {

Registry default_registry() {
    Backend cpu;
    auto describe = [](Backend& b, Target target) {
        const auto& p = *package(target);
        b.target = target;
        b.id = p.id;
        b.revision = p.revision;
        b.dependency = p.requirement;
        b.dependency_download = p.download();
    };
    describe(cpu, Target::cpu);
    cpu.status = Support::experimental;
    cpu.architectures = {"llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "olmoe"};
    cpu.tokenizers = {"llama", "gpt2"};
    cpu.encodings = {"F32","F16","BF16","Q4_0","Q4_1","Q5_0","Q5_1","Q8_0",
                     "Q2_K","Q3_K","Q4_K","Q5_K","Q6_K"};
    cpu.techniques = {{Cache::f16,Support::experimental}};
    cpu.host_overhead = 256 * mib;
    cpu.device_overhead = 0;
    cpu.shared_staging = 0;

    auto vk = cpu;
    describe(vk, Target::vulkan);
    vk.host_overhead = 384 * mib;
    vk.device_overhead = 384 * mib;
    vk.shared_staging = 128 * mib;
    vk.partial = true;
    vk.host_experts = true;
    vk.techniques.push_back({Cache::q8,Support::experimental});
    vk.techniques.push_back({Cache::q8_f16,Support::experimental,"qwen2"});
    auto cuda = vk;
    describe(cuda, Target::cuda);
    cuda.vendor = 0x10de;
    // Pageable CPU weights in this adapter. Reserve additional WDDM and
    // CUDA runtime space even with all transformer blocks on the device.
    cuda.shared_staging = 192 * mib;
    cuda.host_overhead = 512 * mib;
    cuda.techniques.resize(1);
    for (const auto id : {Cache::bf16, Cache::q8_f16, Cache::q8, Cache::q8_q4})
        cuda.techniques.push_back({id, Support::experimental, "qwen2"});
    cuda.host_experts = true; // static placement requires consent
    cpu.techniques.push_back({Cache::q8_f16,Support::experimental});

    // This external engine uses pack-specific placement. Only a scoped
    // ExternalProfile can describe its compatibility and costs.
    Backend strata;
    strata.id = "Strata";
    strata.target = Target::external;
    strata.dependency = "Strata app and hardware-specific engine";
    Registry result;
    result.backends = {cpu, vk, cuda, strata};
    return result;
}

} // namespace miqos::planning
