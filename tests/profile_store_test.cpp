#include "tuning.hpp"
#include "profiles.hpp"
#include "planning_fixture.hpp"
#include <fstream>
#include <wincrypt.h>
#include <iostream>

using namespace miqos::execution;
using namespace planning_fixture;
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

int wmain(int argc, wchar_t** argv) {
    try {
        CHECK(argc == 3);
        const std::wstring_view action(argv[1]);
        auto hw = machine();
        hw.ac_power = true;
        hw.cpu.max_mhz = hw.cpu.limit_mhz = 3000;
        add_gpu(hw);
        auto& gpu = hw.gpu.adapters.front();
        gpu.pci_address = "01:00.0";
        gpu.driver_version = 123;
        auto m = model();
        auto r = request();
        r.limits.gpu.cap_bytes = 0;
        r.limits.ram.cap_bytes = 1536*mib;
        r.context = 128;
        Options o;
        o.tokens = 8;
        o.prompt = L"private test marker";
        o.history = argv[2];
        auto space = opt::generate(hw,m,r,default_registry(),{},opt::Goal::balanced,{19,8});
        CHECK(!space.candidates.empty());
        auto& c = space.candidates.front();
        const auto never = [] { return false; };
        auto open = [&] { return open_history(o,hw,r,m,nullptr,never,true); };
        auto restore = [&] {
            auto copy = space;
            for (auto& item : copy.candidates) item.samples.clear();
            open().restore(copy,hw,r.limits,never,false);
            return copy.candidates.front().samples.size();
        };
        if (action == L"create" || action == L"replace") {
            o.recalibrate = action == L"replace";
            auto h = open();
            if (o.recalibrate) CHECK(h.focus(space,hw,list_profiles(o.history).entries.at(0).id));
            opt::Sample s{10,20,10,6,8,std::string(64,'a'),mib,0,0,mib};
            s.prompt_ms = 1;
            s.ac_start = s.ac_end = 1;
            for (int i = 0; i < 3; ++i) {
                CHECK(h.save(c,s,hw));
                c.samples.push_back(s);
            }
            CHECK(!h.save(c,s,hw));
        } else if (action == L"read") {
            CHECK(restore() == 3);
            ++gpu.adapter_luid;
            CHECK(restore() == 3);
            gpu.driver_version = 124;
            CHECK(!restore());
            gpu.driver_version = 123;
            hw.cpu.features.avx512f = true;
            CHECK(!restore());
            hw.cpu.features.avx512f = false;
            hw.ac_power = false;
            CHECK(!restore());
            hw.ac_power = true;
            hw.ram.available_bytes = 1;
            CHECK(!restore());
            hw.ram.available_bytes = 12288*mib;
            ++r.limits.ram.cap_bytes;
            CHECK(!restore());
            --r.limits.ram.cap_bytes;
            m.revision = "v2";
            CHECK(!restore());
            m.revision = "v1";
            ++r.context;
            CHECK(!restore());
            --r.context;
            o.optimization.goal = opt::Goal::first;
            CHECK(!restore());
            o.optimization.goal = opt::Goal::balanced;
            CHECK(restore() == 3);
            CHECK(!remove_profile(o.history,"../invalid"));
        } else {
            CHECK(action == L"damage");
            const auto id = list_profiles(o.history).entries.at(0).id;
            const auto path = o.history / "profiles4" / (id + ".dat");
            std::ifstream file(path, std::ios::binary);
            std::string blob((std::istreambuf_iterator<char>(file)), {});
            file.close();
            DATA_BLOB encrypted{static_cast<DWORD>(blob.size()), reinterpret_cast<BYTE*>(blob.data())}, raw{};
            CHECK(CryptUnprotectData(&encrypted,nullptr,nullptr,nullptr,nullptr,CRYPTPROTECT_UI_FORBIDDEN,&raw));
            std::string plain(reinterpret_cast<const char*>(raw.pbData),raw.cbData);
            LocalFree(raw.pbData);
            CHECK(plain.find("private test marker") == std::string::npos);
            for (auto state : {ProfileState::obsolete, ProfileState::stale}) {
                auto data = plain;
                if (state == ProfileState::obsolete) data[6] = '5';
                else {
                    const auto start = data.find(id) + id.size() + 1;
                    data.replace(start, data.find(' ',start)-start, "1");
                }
                DATA_BLOB clear{static_cast<DWORD>(data.size()), reinterpret_cast<BYTE*>(data.data())}, sealed{};
                CHECK(CryptProtectData(&clear,nullptr,nullptr,nullptr,nullptr,CRYPTPROTECT_UI_FORBIDDEN,&sealed));
                std::ofstream(path,std::ios::binary).write(reinterpret_cast<char*>(sealed.pbData),sealed.cbData);
                LocalFree(sealed.pbData);
                CHECK(list_profiles(o.history).entries.at(0).state == state && !restore());
            }
            std::ofstream(path) << "corrupt";
            CHECK(!restore());
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
