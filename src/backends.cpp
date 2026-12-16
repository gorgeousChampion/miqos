#include "recommend.hpp"

namespace miqos::planning {

Registry default_registry() {
    Backend cpu;
    cpu.id = "llama.cpp CPU";
    cpu.revision = "b13361";
    cpu.dependency = "Windows x64 AVX2/FMA package";
    cpu.dependency_download = 26'100'000; // rounded release page sizes
    cpu.status = Support::experimental;
    cpu.architectures = {"llama", "qwen2", "qwen3", "qwen3moe"};
    cpu.tokenizers = {"llama", "gpt2"};
    cpu.encodings = {"F32","F16","BF16","Q4_0","Q4_1","Q5_0","Q5_1","Q8_0",
                     "Q2_K","Q3_K","Q4_K","Q5_K","Q6_K"};
    cpu.techniques = {{"standard","FP16",1,2,false,Support::experimental}};
    cpu.host_overhead = 256 * mib;
    cpu.device_overhead = 0;
    cpu.shared_staging = 0;

    auto vk = cpu;
    vk.id = "llama.cpp Vulkan";
    vk.target = Target::vulkan;
    vk.dependency = "Windows x64 package and a compatible Vulkan driver";
    vk.dependency_download = 29'200'000;
    vk.host_overhead = 384 * mib;
    vk.device_overhead = 384 * mib;
    vk.shared_staging = 64 * mib;
    vk.partial = true;
    vk.host_experts = true;
    vk.techniques.push_back({"Flash Attention","Q8_0",32,34,true,Support::experimental});
    vk.techniques.push_back({"Flash Attention","Q4_0",32,18,true,Support::experimental});
    cpu.techniques.push_back({"quantized keys","Q8_0 keys / FP16 values",32,34,true,Support::experimental,true});

    // This external engine uses pack-specific placement. Only a scoped
    // ExternalProfile can describe its compatibility and costs.
    Backend strata;
    strata.id = "Strata";
    strata.target = Target::external;
    strata.dependency = "Strata app and hardware-specific engine";
    Registry result;
    result.backends = {cpu, vk, strata};
    return result;
}

} // namespace miqos::planning
