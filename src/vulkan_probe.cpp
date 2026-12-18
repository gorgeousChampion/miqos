#include "recommend.hpp"

#include <windows.h>
#include <array>
#include <bit>
#include <algorithm>

namespace miqos::planning {
namespace {

// Small subset of the Windows x64 Vulkan 1.2 C ABI. Only query physical
// devices. No logical device, shader, queue or GPU allocation is created.
// Properties2 and Features2 have fixed-size outputs, for which we only
// consume the prefix and the explicitly chained structures.
using Handle = void*;
using U = std::uint32_t;
constexpr U api12 = (1u << 22) | (2u << 12);
struct Application {
    U type = 0;
    const void* next = nullptr;
    const char* name = "miqos";
    U version = 1;
    const char* engine = nullptr;
    U engine_version = 0, api = api12;
};
struct InstanceInfo {
    U type = 1;
    const void* next = nullptr;
    U flags = 0;
    const Application* app = nullptr;
    U layers = 0;
    const char* const* layer_names = nullptr;
    U extensions = 0;
    const char* const* extension_names = nullptr;
};
struct Identity {
    U type = 1000071004;
    void* next = nullptr;
    unsigned char uuid[16]{}, driver[16]{};
    Bytes luid{};
    U mask{}, valid{};
};
struct Properties {
    U type = 1000059001;
    Identity* next = nullptr;
    U version{}, driver{}, vendor{}, device{};
    std::array<std::byte, 1024> unused{};
};
struct Storage {
    U type = 1000083000;
    void* next = nullptr;
    U buffer16{}, uniform16{}, push16{}, input16{};
};
struct Features {
    U type = 1000059000;
    Storage* next = nullptr;
    U unused[55]{};
};
struct Queue { U flags, count, bits, extent[3]; };
static_assert(sizeof(void*) == 8 && sizeof(InstanceInfo) == 64 && sizeof(Identity) == 64);
static_assert(offsetof(Properties, version) == 16 && sizeof(Storage) == 32 && sizeof(Queue) == 24);

struct Session {
    HMODULE dll = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    Handle instance{};
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    template<class F> F resolve(const char* name) const {
        return std::bit_cast<F>(GetProcAddress(dll, name));
    }
    using Destroy = void (*)(Handle, const void*);
    Destroy destroy{};
    ~Session() {
        if (instance && destroy) destroy(instance, nullptr);
        if (dll) FreeLibrary(dll);
    }
};
} // namespace

bool cuda_driver_present() {
    wchar_t system[MAX_PATH]{};
    const auto length = GetSystemDirectoryW(system, MAX_PATH);
    std::error_code error;
    return length && length < MAX_PATH &&
        std::filesystem::is_regular_file(std::filesystem::path(system) / L"nvcuda.dll", error);
}

std::vector<Acceleration> probe_vulkan(const GpuProfile& adapters) {
    std::vector<Acceleration> result;
    if (adapters.adapters.empty()) return result;
    Session vk;
    if (!vk.dll) return result;
    const auto create = vk.resolve<int (*)(const InstanceInfo*, const void*, Handle*)>("vkCreateInstance");
    vk.destroy = vk.resolve<Session::Destroy>("vkDestroyInstance");
    const auto list = vk.resolve<int (*)(Handle, U*, Handle*)>("vkEnumeratePhysicalDevices");
    const auto properties = vk.resolve<void (*)(Handle, Properties*)>("vkGetPhysicalDeviceProperties2");
    const auto features = vk.resolve<void (*)(Handle, Features*)>("vkGetPhysicalDeviceFeatures2");
    const auto queues = vk.resolve<void (*)(Handle, U*, Queue*)>("vkGetPhysicalDeviceQueueFamilyProperties");
    if (!create || !vk.destroy || !list || !properties || !features || !queues) return result;
    Application app;
    InstanceInfo info;
    info.app = &app;
    Handle instance{};
    if (create(&info, nullptr, &instance) != 0) return result;
    vk.instance = instance;
    Handle devices[32]{};
    U count = 32;
    if (list(instance, &count, devices) != 0 || count > 32) return result;
    for (U i = 0; i < count; ++i) {
        Identity id;
        Properties props;
        props.next = &id;
        properties(devices[i], &props);
        if (!id.valid || id.mask != 1 || props.version < api12) continue;
        const auto matches = [&](const GpuInfo& gpu) {
            return gpu.adapter_luid == id.luid && gpu.vendor_id == props.vendor &&
                   gpu.device_id == props.device && gpu.physical_adapter_count == 1u;
        };
        if (std::count_if(adapters.adapters.begin(), adapters.adapters.end(), matches) != 1) continue;
        Storage storage;
        Features caps;
        caps.next = &storage;
        features(devices[i], &caps);
        Queue families[64]{};
        U n = 64;
        queues(devices[i], &n, families);
        if (!storage.buffer16 || n > 64 || std::none_of(families, families + n,
            [](Queue q) { return q.count && (q.flags & 2u); })) continue;
        result.push_back({id.luid, props.vendor, Target::vulkan, Support::experimental,
                          "Vulkan 1.2+, compute queue and 16-bit storage matched by Windows adapter ID", {}});
    }
    return result;
}
} // namespace miqos::planning
