#include "tuning.hpp"
#include <wincrypt.h>

#include <array>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace miqos::execution {
namespace fs = std::filesystem;
namespace {
using namespace std::chrono;

auto timestamp() { return duration_cast<seconds>(system_clock::now().time_since_epoch()).count(); }

std::string key(const History& history, const opt::Candidate& c) {
    const auto& k = c.plan.key;
    const auto& t = c.settings;
    std::ostringstream out;
    out << history.identity << ' ' << std::quoted(k.backend) << ' ' << std::quoted(k.build) << ' '
        << std::quoted(k.technique) << ' ' << std::quoted(k.cache) << ' ' << k.context << ' ' << k.threads
        << ' ' << k.luid.value_or(0) << ' ' << k.gpu_layers << ' ' << k.cache_on_device << ' '
        << k.output_on_device << ' ' << t.batch << ' ' << t.micro << ' ' << t.flash << ' ' << t.affinity;
    if (t.loading != opt::Loading::copy) out << " loading-v1 " << opt::name(t.loading);
    if (c.plan.moe) out << " moe-v1 " << k.cpu_expert_layers;
    return sha256(out.str());
}

struct Blob : DATA_BLOB {
    Blob() : DATA_BLOB{} {}
    ~Blob() { LocalFree(pbData); }
};

std::optional<opt::Sample> read_sample(const fs::path& path, const std::string& id,
                                      Count& limit, Count& temp, std::string_view& reason) {
    reason = "invalid-record";
    auto raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (raw == INVALID_HANDLE_VALUE) {
        if (GetLastError() == ERROR_FILE_NOT_FOUND) reason = "absent";
        return {};
    }
    auto file = own(raw);
    std::array<BYTE, 4096> buffer;
    BY_HANDLE_FILE_INFORMATION info{};
    DWORD n{};
    if (!GetFileInformationByHandle(raw, &info) || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT ||
        info.nFileSizeHigh || !info.nFileSizeLow || info.nFileSizeLow > buffer.size() ||
        !ReadFile(raw, buffer.data(), info.nFileSizeLow, &n, nullptr) || n != info.nFileSizeLow) return {};
    DATA_BLOB sealed{n, buffer.data()};
    Blob plain;
    if (!CryptUnprotectData(&sealed, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &plain)
        || plain.cbData > buffer.size()) return {};
    std::istringstream in(std::string(reinterpret_cast<const char*>(plain.pbData), plain.cbData));
    std::string binding;
    long long created{};
    opt::Sample s;
    if (!(in >> binding >> created >> s.first_ms >> s.total_ms >> s.decode_ms >> s.input >> s.output
          >> s.output_hash >> s.ws >> s.local >> s.shared >> s.commit >> s.min_limit >> s.max_limit
          >> s.peak_temp >> s.peak_power >> s.min_clock >> s.max_clock >> s.ac_start >> s.ac_end
          >> s.prompt_ms >> s.load_ms >> s.init_ms >> limit >> temp)
        || !in.eof() || binding != id) return {};
    const auto now = timestamp();
    if (created > now || created < now - 7*86400) {
        reason = "expired-or-future";
        return {};
    }
    s.historical = true;
    return s;
}

Count temperature(const HardwareProfile& hw, const opt::Candidate& c) {
    for (const auto& g : hw.gpu.adapters)
        if (g.adapter_luid == c.plan.key.luid) return g.telemetry.temperature_deci_c.value_or(0);
    return 0;
}
} // namespace

std::string operating_identity(const HardwareProfile& h) {
    const auto& cpu = h.cpu;
    std::ostringstream out;
    out << int(h.platform) << ' ' << (h.ac_power ? int(*h.ac_power) : -1) << ' ' << h.ram.total_bytes
        << ' ' << std::quoted(cpu.model) << ' ' << cpu.physical_cores << ' ' << cpu.logical_processors
        << ' ' << cpu.max_mhz.value_or(0) << ' ' << cpu.limit_mhz.value_or(0)
        << ' ' << cpu.features.avx2 << cpu.features.fma;
    for (auto [level, n] : cpu.core_classes) out << " class " << level << ' ' << n;
    for (auto [level, mask] : cpu.core_masks) out << " mask " << level << ' ' << mask;
    for (const auto& g : h.gpu.adapters)
        out << " gpu " << g.adapter_luid << ' ' << g.vendor_id << ' ' << g.device_id << ' '
            << g.pci_address << ' ' << g.driver_version.value_or(0) << ' ' << g.dedicated_video_bytes << ' '
            << int(g.deployment) << ' ' << g.telemetry.max_bandwidth_bps.value_or(0);
    return sha256(out.str());
}

History open_history(const Options& o, const HardwareProfile& hw, const Request& r, const Model& model,
                     HANDLE file, const Cancel& abort, bool create) {
    if (!o.persist) return {{}, {}, "disabled"};
    if (!hw.ac_power || !hw.cpu.max_mhz || !hw.cpu.limit_mhz) return {{}, {}, "unknown-host-power"};
    auto root = o.history;
    if (root.empty()) {
        wchar_t app[32768]{};
        auto n = GetEnvironmentVariableW(L"LOCALAPPDATA", app, 32768);
        if (!n || n >= 32768) return {};
        root = fs::path(app) / L"Miqos" / L"calibration";
    }
    std::error_code ec;
    root = fs::absolute(root, ec);
    if (ec || GetDriveTypeW(root.root_path().c_str()) != DRIVE_FIXED) return {};
    if (!create && !fs::is_directory(root, ec)) return {{}, {}, "no-store"};
    const auto host = operating_identity(hw);
    std::ostringstream input;
    input << "miqos-3 " << host << ' ' << int(r.task) << ' ' << int(r.priority)
          << ' ' << int(r.limits.responsiveness) << ' ' << r.limits.ram.cap_bytes << ' ' << r.limits.ram.reserve_bytes
          << ' ' << r.limits.gpu.cap_bytes << ' ' << r.limits.gpu.reserve_bytes << ' ' << r.reserve_cores
          << ' ' << o.tokens << ' ' << model.info.file_bytes << ' ' << o.telemetry << ' '
          << sha256({reinterpret_cast<const char*>(o.prompt.data()), o.prompt.size()*sizeof(wchar_t)});
    if (r.fixed_cache || r.auto_cache || r.advanced)
        input << " kv " << r.auto_cache << ' ' << r.advanced << ' ' << int(r.fixed_cache.value_or(Cache::f16));
    // Check the bucket first so an ordinary Instant miss never scans model weights.
    // Short path components are lookup hints only. Bind every field in
    // full in the protected record, including the exact model and CLI.
    const auto machine = root / ("v3-" + host.substr(0, 16));
    if (!create && !fs::is_directory(machine, ec)) return {{}, {}, "no-host-driver-or-power-match"};
    const auto bucket = machine / sha256(input.str()).substr(0, 16);
    if (!create && !fs::is_directory(bucket, ec)) return {{}, {}, "no-workload-or-policy-match"};
    wchar_t exe[32768]{};
    const auto n = GetModuleFileNameW(nullptr, exe, 32768);
    if (!n || n >= 32768) return {};
    auto binary = own(CreateFileW(exe, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
    const auto build = digest(binary.get(), abort);
    const auto revision = model.revision.empty() ? digest(file, abort) : model.revision;
    if (build.empty() || revision.empty()) return {{}, {}, "identity-unverified"};
    const auto binding = sha256(input.str() + " " + revision + " " + build);
    const auto folder = bucket / binding.substr(0, 16);
    if (!create && !fs::is_directory(folder, ec)) return {{}, {}, "no-model-or-executable-match"};
    if (create) fs::create_directories(folder, ec);
    if (ec) return {};
    return {folder, binding, "bound"};
}

Evidence classify(const opt::Candidate& c, const opt::Sample& s, Count tokens, const HardwareProfile& hw,
                  Count start_limit, Count start_temp) {
    if (!c.plan.key.luid)
        return opt::acceptable(c, s, tokens) ? Evidence::strict : Evidence::invalid;
    // First require a valid observation at capture. A change in the
    // present operating point cannot rehabilitate a rejected trial.
    auto original = c;
    original.plan.key.power.gpu_limit_mw = start_limit;
    if (!opt::acceptable(original, s, tokens)) return Evidence::invalid;
    for (const auto& g : hw.gpu.adapters) {
        if (g.adapter_luid != c.plan.key.luid) continue;
        const auto now = g.telemetry.temperature_deci_c.value_or(0);
        const auto limit = g.telemetry.enforced_mw.value_or(0);
        if (!g.driver_version || !now || !start_temp || !limit) return Evidence::telemetry;
        const auto delta = now > start_temp ? now - start_temp : start_temp - now;
        if (now >= 800 || start_temp >= 800 || (now >= 700) != (start_temp >= 700) || delta > 100)
            return Evidence::thermal;
        original.plan.key.power.gpu_limit_mw = limit;
        if (delta <= 50 && opt::acceptable(original, s, tokens)) return Evidence::strict;
        if (s.min_limit >= .85 * limit && s.max_limit <= 1.15 * limit) return Evidence::forecast;
        return Evidence::power;
    }
    return Evidence::telemetry;
}

void History::restore(opt::Space& space, const HardwareProfile& hw, const ResourcePolicy& limits,
                      const Cancel& abort, bool details) const {
    if (details) std::cout << "History lookup=" << status << '\n';
    if (identity.empty()) return;
    const auto resources = budget_resources(hw, limits);
    Count found{}, accepted{}, hints{}, infeasible{};
    for (size_t index = 0; index < space.candidates.size(); ++index) {
        auto& c = space.candidates[index];
        const auto id = key(*this, c);
        for (int i = 0; i < 3; ++i) {
            if (abort()) return;
            const auto slot = id + std::to_string(i);
            Count limit{}, temp{};
            std::string_view reason;
            auto s = read_sample(directory / (slot + ".dat"), slot, limit, temp, reason);
            if (!s && reason == "absent") break;
            ++found;
            if (s) {
                const auto use = classify(c, *s, space.tokens, hw, limit, temp);
                switch (use) {
                case Evidence::invalid: reason = "invalid-sample"; break;
                case Evidence::power: reason = "power-mismatch"; break;
                case Evidence::thermal: reason = "thermal-mismatch"; break;
                case Evidence::telemetry: reason = "missing-driver-or-telemetry"; break;
                case Evidence::forecast:
                case Evidence::strict:
                    if (s->commit > limits.ram.cap_bytes ||
                        !resources.fits({s->ws, s->local, s->shared, c.plan.key.luid})) {
                        ++infeasible;
                        reason = "compatible-peak-infeasible";
                    } else if (use == Evidence::forecast) {
                        ++hints;
                        c.trial_floor_ms = std::max(c.trial_floor_ms, s->total_ms);
                        reason = "cost-only-drift";
                    } else {
                        ++accepted;
                        c.samples.push_back(*s);
                        reason = "accepted";
                    }
                    break;
                }
            }
            if (details) std::cout << "History candidate=" << index << " slot=" << i << " result=" << reason
                << " capture_mW=" << limit << " current_mW=" << c.plan.key.power.gpu_limit_mw.value_or(0)
                << " capture_deciC=" << temp << " current_deciC=" << temperature(hw, c) << '\n';
            // Keep slots contiguous when the next trial is persisted.
            if (reason != "accepted") break;
        }
    }
    if (details) std::cout << "History records=" << found << " accepted=" << accepted << " cost_only=" << hints
        << " infeasible=" << infeasible << (found ? "" : " no-matching-backend-build-or-settings") << '\n';
}

bool History::save(const opt::Candidate& c, const opt::Sample& s, const HardwareProfile& hw) const {
    if (identity.empty() || c.samples.size() >= 3) return false;
    const auto id = key(*this, c) + std::to_string(c.samples.size());
    std::ostringstream out;
    out << std::setprecision(17) << id << ' ' << timestamp() << ' ' << s.first_ms << ' ' << s.total_ms
        << ' ' << s.decode_ms << ' ' << s.input << ' ' << s.output << ' ' << s.output_hash
        << ' ' << s.ws << ' ' << s.local << ' ' << s.shared << ' ' << s.commit << ' ' << s.min_limit
        << ' ' << s.max_limit << ' ' << s.peak_temp << ' ' << s.peak_power << ' ' << s.min_clock
        << ' ' << s.max_clock << ' ' << s.ac_start << ' ' << s.ac_end
        << ' ' << s.prompt_ms << ' ' << s.load_ms << ' ' << s.init_ms
        << ' ' << c.plan.key.power.gpu_limit_mw.value_or(0) << ' ' << temperature(hw, c);
    auto text = out.str();
    DATA_BLOB plain{static_cast<DWORD>(text.size()), reinterpret_cast<BYTE*>(text.data())};
    Blob sealed;
    if (!CryptProtectData(&plain, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &sealed)) return false;
    auto path = directory / (id + ".dat");
    auto temp = directory / (id + "." + std::to_string(GetCurrentProcessId()) + ".tmp");
    auto raw = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return false;
    auto handle = own(raw);
    DWORD n{};
    if (!WriteFile(raw, sealed.pbData, sealed.cbData, &n, nullptr) || n != sealed.cbData || !FlushFileBuffers(raw))
        return false;
    handle.reset();
    return MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE;
}
} // namespace miqos::execution
