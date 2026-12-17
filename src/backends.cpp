#include "recommend.hpp"

namespace miqos::planning {

Registry default_registry() {
    Backend cpu;
    cpu.id = "llama.cpp CPU";
    cpu.revision = "b13361";
    cpu.dependency = "Windows x64 package with AVX2/FMA CPU backend";
    cpu.dependency_download = 30'597'316; // b13361 Vulkan archive contains both backends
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
    vk.host_overhead = 384 * mib;
    vk.device_overhead = 384 * mib;
    vk.shared_staging = 128 * mib;
    vk.partial = true;
    vk.host_experts = true;
    vk.techniques.push_back({"Flash Attention","Q8_0",32,34,true,Support::experimental});
    vk.techniques.push_back({"Flash Attention","Q4_0",32,18,true,Support::experimental});
    vk.techniques.push_back({"quantized keys","Q8_0 keys / FP16 values",32,34,true,
                             Support::experimental,true,"qwen2"});
    auto cuda = vk;
    cuda.id = "llama.cpp CUDA";
    cuda.target = Target::cuda;
    cuda.vendor = 0x10de;
    // Pageable CPU weights in this adapter. Reserve additional WDDM and
    // CUDA runtime space even with all transformer blocks on the device.
    cuda.shared_staging = 192 * mib;
    cuda.host_overhead = 512 * mib;
    cuda.dependency = "b13361 CUDA 12.4 package, runtime and compatible NVIDIA driver";
    cuda.dependency_download = 779'596'125; // package plus runtime archives
    cuda.techniques.resize(1);
    cuda.host_experts = false;
    cpu.techniques.push_back({"quantized keys","Q8_0 keys / FP16 values",32,34,true,Support::experimental,true});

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
