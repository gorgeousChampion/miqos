#include "tuning.hpp"
#include "profiles.hpp"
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

using Clock = steady_clock;
double ms(Clock::time_point t) { return duration<double,std::milli>(Clock::now()-t).count(); }

constexpr size_t capacity = 512;
constexpr size_t record_limit = 16384;

bool valid_id(std::string_view id) {
    return id.size() == 80 && id.find_first_not_of("0123456789abcdef") == id.npos;
}

fs::path history_root(fs::path path) {
    if (path.empty()) {
        wchar_t app[32768]{};
        auto n = GetEnvironmentVariableW(L"LOCALAPPDATA", app, 32768);
        if (!n || n >= 32768) return {};
        path = fs::path(app) / L"Miqos" / L"calibration";
    }
    std::error_code ec;
    auto root = fs::absolute(path, ec).lexically_normal();
    if (ec || GetDriveTypeW(root.root_path().c_str()) != DRIVE_FIXED) return {};
    return root;
}

bool safe_dir(const fs::path& folder) {
    const auto a = GetFileAttributesW(folder.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) && !(a & FILE_ATTRIBUTE_REPARSE_POINT);
}

std::vector<std::string> inventory(const fs::path& store, bool& truncated) {
    std::vector<std::string> names;
    if (!safe_dir(store)) return names;
    std::error_code ec;
    size_t count{};
    for (fs::directory_iterator it(store, ec), end; !ec && it != end; it.increment(ec)) {
        if (++count > capacity * 2 + 2) { truncated = true; break; }
        auto path = it->path();
        if (path.extension() != L".dat") continue;
        const auto name = path.stem().wstring();
        if (name.size() == 80 && name.find_first_not_of(L"0123456789abcdef") == name.npos) {
            if (names.size() == capacity) { truncated = true; break; }
            names.push_back(path.stem().string());
        }
    }
    if (ec) truncated = true;
    return names;
}

// The lock is held only for a read-modify-replace or removal, never during inference.
Handle writer(const fs::path& folder) {
    auto file = CreateFileW((folder / L"writer.lock").c_str(), GENERIC_WRITE, 0, nullptr,
                            OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    return Handle(file == INVALID_HANDLE_VALUE ? nullptr : file, CloseHandle);
}

std::string settings(const opt::Candidate& c, const HardwareProfile& hw) {
    const auto& k = c.plan.key;
    const auto& t = c.settings;
    std::ostringstream out;
    out << "backend=" << k.backend << " build=" << k.build << " cache=" << k.cache
        << " method=" << k.technique << " ctx=" << k.context << " threads=" << k.threads
        << " blocks=" << k.gpu_layers << '/' << k.layers << " gpuKV=" << k.cache_on_device
        << " gpuOutput=" << k.output_on_device << " batch=" << t.batch << '/' << t.micro
        << " flash=" << t.flash << " affinity=" << t.affinity << " loading=" << opt::name(t.loading);
    if (c.plan.moe) out << " cpuExpertBlocks=" << k.cpu_expert_layers;
    if (k.luid) for (const auto& gpu : hw.gpu.adapters)
        if (gpu.adapter_luid == k.luid)
            out << " pci=" << gpu.pci_address << " device=" << gpu.vendor_id << '/' << gpu.device_id
                << " driver=" << gpu.driver_version.value_or(0) << " vram=" << gpu.dedicated_video_bytes;
    return out.str();
}

struct Capture {
    opt::Sample sample;
    Count limit{}, temp{};
};

struct Record {
    ProfileInfo info;
    std::vector<Capture> rows;
};

std::optional<std::string> unseal(const fs::path& path, LookupTimes& times) {
    const auto start = Clock::now();
    auto raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return {};
    auto file = own(raw);
    std::array<BYTE, record_limit> buffer;
    BY_HANDLE_FILE_INFORMATION info{};
    DWORD n{};
    if (!GetFileInformationByHandle(raw, &info) || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT ||
        info.nFileSizeHigh || !info.nFileSizeLow || info.nFileSizeLow > buffer.size() ||
        !ReadFile(raw, buffer.data(), info.nFileSizeLow, &n, nullptr) || n != info.nFileSizeLow) return {};
    times.files += ms(start);
    const auto begin = Clock::now();
    DATA_BLOB sealed{n, buffer.data()};
    Blob plain;
    const auto ok = CryptUnprotectData(&sealed, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &plain);
    times.decrypt += ms(begin);
    if (!ok || plain.cbData > buffer.size()) return {};
    return std::string(reinterpret_cast<const char*>(plain.pbData), plain.cbData);
}

bool parse_capture(std::istream& in, Capture& row) {
    auto& s = row.sample;
    s.historical = true;
    return bool(in >> s.first_ms >> s.total_ms >> s.decode_ms >> s.input >> s.output
          >> s.output_hash >> s.ws >> s.local >> s.shared >> s.commit >> s.min_limit >> s.max_limit
          >> s.peak_temp >> s.peak_power >> s.min_clock >> s.max_clock >> s.ac_start >> s.ac_end
          >> s.prompt_ms >> s.load_ms >> s.init_ms >> row.limit >> row.temp);
}

Record read_record(const fs::path& store, const std::string& id, LookupTimes& times) {
    Record result;
    auto& p = result.info;
    p.id = id;
    const auto raw = unseal(store / (id + ".dat"), times);
    if (!raw) return result;
    const auto start = Clock::now();
    std::istringstream in(*raw);
    std::string schema, binding;
    Count count{};
    if (!(in >> schema >> binding) || binding != id) return result;
    if (schema != "miqos-4") { p.state = ProfileState::obsolete; return result; }
    if (!(in >> p.created >> std::quoted(p.configuration) >> count) || !count || count > 3 ||
        p.configuration.size() > 4096 || p.configuration.find_first_of("\r\n") != std::string::npos) return result;
    result.rows.resize(count);
    for (auto& row : result.rows) {
        if (!parse_capture(in, row)) return result;
        p.observations.push_back(row.sample);
    }
    if (!in.eof()) return result;
    const auto now = timestamp();
    p.state = p.created > now || p.created < now - 7*86400 ? ProfileState::stale :
              count == 3 ? ProfileState::complete : ProfileState::partial;
    times.parse += ms(start);
    return result;
}

std::string_view state_name(ProfileState state) {
    switch (state) {
    case ProfileState::partial: return "partial evidence";
    case ProfileState::complete: return "three samples, live checks required";
    case ProfileState::stale: return "expired or future, recalibrate";
    case ProfileState::obsolete: return "unsupported schema";
    default: return "unreadable or damaged";
    }
}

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
    const auto root = history_root(o.history);
    if (root.empty()) return {};
    std::error_code ec;
    if (!create && !o.profile_check && !fs::is_directory(root, ec)) return {{}, {}, "no-store"};
    const auto host = operating_identity(hw);
    std::ostringstream input;
    input << "miqos-3 " << host << ' ' << int(r.task) << ' ' << int(r.priority)
          << ' ' << int(r.limits.responsiveness) << ' ' << r.limits.ram.cap_bytes << ' ' << r.limits.ram.reserve_bytes
          << ' ' << r.limits.gpu.cap_bytes << ' ' << r.limits.gpu.reserve_bytes << ' ' << r.reserve_cores
          << ' ' << o.tokens << ' ' << model.info.file_bytes << ' ' << o.telemetry << ' '
          << sha256({reinterpret_cast<const char*>(o.prompt.data()), o.prompt.size()*sizeof(wchar_t)});
    if (r.fixed_cache || r.auto_cache || r.advanced)
        input << " kv " << r.auto_cache << ' ' << r.advanced << ' ' << int(r.fixed_cache.value_or(Cache::f16));
    const auto machine = root / ("v3-" + host.substr(0, 16));
    const auto bucket = machine / sha256(input.str()).substr(0, 16);
    // Windows adapter LUIDs are boot-local. Use topology, PCI identity,
    // driver and capacities for persistence. Delivery still checks live LUIDs.
    auto stable = hw;
    stable.ac_power.reset();
    stable.cpu.limit_mhz.reset();
    for (auto& g : stable.gpu.adapters) {
        g.adapter_luid = 0;
        g.telemetry = {};
    }
    std::sort(stable.gpu.adapters.begin(), stable.gpu.adapters.end(),
              [](const auto& a, const auto& b) { return a.pci_address < b.pci_address; });
    const auto& features = hw.cpu.features;
    const auto hardware = sha256(operating_identity(stable) + std::to_string(features.sse42)
        + std::to_string(features.avx) + std::to_string(features.avx512f));
    std::ostringstream spec;
    spec << "hardware=" << hardware << " cores=" << hw.cpu.physical_cores << '/' << hw.cpu.logical_processors
         << " avx2=" << features.avx2 << " fma=" << features.fma << " ram=" << hw.ram.total_bytes
         << " ac=" << *hw.ac_power << " cpuLimit=" << *hw.cpu.limit_mhz
         << " ramCap=" << r.limits.ram.cap_bytes << " gpuCap=" << r.limits.gpu.cap_bytes
         << " objective=" << opt::objective(o.optimization.goal) << " task=" << int(r.task)
         << " outputTokens=" << o.tokens << " context=" << r.context << '/' << r.preferred_context
         << " moe=" << r.experimental_moe << " validated=" << r.validated_only;
    // Legacy prefix is "miqos-3 " followed by the boot-specific host hash.
    const auto workload = spec.str() + input.str().substr(std::string_view("miqos-3 ").size() + host.size());
    History h;
    h.recalibrate = o.recalibrate;
    h.store = root / "profiles4";
    const auto file_start = Clock::now();
    if (create) {
        fs::create_directories(h.store, ec);
        if (ec || !safe_dir(h.store)) return {};
    }
    if (fs::exists(h.store, ec) && !safe_dir(h.store)) return {};
    const auto legacy = safe_dir(bucket);
    bool truncated{};
    h.names = inventory(h.store, truncated);
    if (truncated) return {{}, {}, "storage-limit"};
    h.time.files = ms(file_start);
    // Reject unrelated binaries before reading any model weights.
    const auto binary_start = Clock::now();
    wchar_t exe[32768]{};
    const auto n = GetModuleFileNameW(nullptr, exe, 32768);
    if (!n || n >= 32768) return {};
    auto binary = own(CreateFileW(exe, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
    const auto build = digest(binary.get(), abort);
    h.time.executable = ms(binary_start);
    h.route = sha256(workload + build).substr(0, 16);
    const bool matched = std::any_of(h.names.begin(), h.names.end(),
        [&](const auto& id) { return id.starts_with(h.route); });
    if (!matched && !legacy && !create && !o.profile_check && o.recalibrate_id.empty()) {
        h.status = "no-workload-or-policy-match";
        return h;
    }
    const auto model_start = Clock::now();
    const auto revision = model.revision.empty() ? digest(file, abort) : model.revision;
    h.time.model = model.revision.empty() ? ms(model_start) : o.model_verified_ms;
    if (build.empty() || revision.empty()) return {{}, {}, "identity-unverified"};
    h.binding = sha256(workload + " " + revision + " " + build);
    h.configuration = spec.str() + " model=" + revision + " binary=" + build +
        " architecture=" + model.info.architecture + " quant=" + std::string(gguf::file_type_name(*model.info.file_type));
    h.identity = sha256(input.str() + " " + revision + " " + build);
    if (legacy) h.directory = bucket / h.identity.substr(0, 16);
    h.status = h.recalibrate ? "recalibrating" : "bound";
    return h;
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

bool History::focus(opt::Space& space, const HardwareProfile& hw, const std::string& id) const {
    if (!valid_id(id) || binding.empty() || !recalibrate) return false;
    auto& candidates = space.candidates;
    const auto found = std::find_if(candidates.begin(), candidates.end(), [&](const auto& c) {
        return route + sha256(binding + configuration + " " + settings(c, hw)) == id;
    });
    if (found == candidates.end() || std::find(names.begin(), names.end(), id) == names.end()) return false;
    if (found != candidates.begin()) {
        std::iter_swap(found, candidates.begin()+1);
        candidates.resize(2);
    }
    return true;
}

void History::restore(opt::Space& space, const HardwareProfile& hw, const ResourcePolicy& limits,
                      const Cancel& abort, bool details) const {
    if (details) std::cout << "History lookup=" << status << '\n';
    if (identity.empty() || recalibrate) {
        if (status != "disabled") std::cout << (recalibrate ? "Recalibrating with fresh trials.\n" :
            "No compatible saved optimization. Using current estimates.\n");
        return;
    }
    const auto resources = budget_resources(hw, limits);
    Count found{}, accepted{}, hints{}, infeasible{}, invalid{};
    for (size_t index = 0; index < space.candidates.size(); ++index) {
        auto& c = space.candidates[index];
        const auto config = configuration + " " + settings(c, hw);
        const auto profile_id = route + sha256(binding + config);
        const bool current = std::find(names.begin(), names.end(), profile_id) != names.end();
        if (!current && directory.empty()) continue;
        Record record;
        if (current) {
            record = read_record(store, profile_id, time);
            if (record.info.configuration != config || (record.info.state != ProfileState::complete &&
                record.info.state != ProfileState::partial)) {
                ++invalid;
                if (details) std::cout << "Profile " << profile_id << " " << state_name(record.info.state) << '\n';
                continue;
            }
        }
        const auto id = key(*this, c);
        for (int i = 0; i < 3; ++i) {
            if (abort()) return;
            const auto slot = id + std::to_string(i);
            Count limit{}, temp{};
            std::string_view reason;
            std::optional<opt::Sample> s;
            if (current) {
                if (static_cast<size_t>(i) >= record.rows.size()) break;
                const auto& row = record.rows[i];
                s = row.sample;
                limit = row.limit;
                temp = row.temp;
            } else s = read_sample(directory / (slot + ".dat"), slot, limit, temp, reason);
            const auto start = Clock::now();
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
            time.evaluate += ms(start);
            if (details) std::cout << "History candidate=" << index << " slot=" << i << " result=" << reason
                << " capture_mW=" << limit << " current_mW=" << c.plan.key.power.gpu_limit_mw.value_or(0)
                << " capture_deciC=" << temp << " current_deciC=" << temperature(hw, c) << '\n';
            // Keep slots contiguous when the next trial is persisted.
            if (reason != "accepted") break;
        }
    }
    if (invalid) std::cout << "Saved profiles expired or unreadable. Recalibration may help.\n";
    if (accepted) std::cout << "Restored " << accepted << " compatible trial samples. Selection still requires a stable comparison.\n";
    else if (infeasible) std::cout << "Saved usage exceeds current resources. Using a fresh estimate.\n";
    else if (found) std::cout << "Previous measurements need revalidation. Check power, temperature and calibration age.\n";
    else std::cout << "No matching saved configuration. Using current estimates.\n";
    if (details) std::cout << "History records=" << found << " accepted=" << accepted << " cost_only=" << hints
        << " infeasible=" << infeasible << (found ? "" : " no-matching-backend-build-or-settings") << '\n';
}

bool History::save(const opt::Candidate& c, const opt::Sample& s, const HardwareProfile& hw) const {
    if (binding.empty() || c.samples.size() >= 3 || !safe_dir(store)) return false;
    const auto config = configuration + " " + settings(c, hw);
    const auto id = route + sha256(binding + config);
    auto guard = writer(store);
    if (!guard) return false;
    const auto path = store / (id + ".dat");
    std::error_code ec;
    const auto exists = fs::exists(path, ec);
    if (ec) return false;
    Record record;
    auto created = timestamp();
    if (exists) {
        record = read_record(store, id, time);
        if (record.info.state == ProfileState::obsolete) return false;
        if (recalibrate && c.samples.empty()) record.rows.clear();
        else {
            if (record.info.state != ProfileState::partial || record.info.configuration != config) return false;
            created = record.info.created;
        }
    } else {
        bool full{};
        if (inventory(store, full).size() >= capacity || full) return false;
    }
    if (record.rows.size() != c.samples.size()) return false;
    for (size_t i = 0; i < record.rows.size(); ++i)
        if (record.rows[i].sample.total_ms != c.samples[i].total_ms ||
            record.rows[i].sample.output_hash != c.samples[i].output_hash) return false;
    record.rows.push_back({s,c.plan.key.power.gpu_limit_mw.value_or(0),temperature(hw,c)});
    std::ostringstream out;
    out << "miqos-4 " << id << ' ' << created << ' ' << std::quoted(config) << ' ' << record.rows.size();
    for (const auto& row : record.rows) {
        const auto& v = row.sample;
        out << std::setprecision(17) << ' ' << v.first_ms << ' ' << v.total_ms
            << ' ' << v.decode_ms << ' ' << v.input << ' ' << v.output << ' ' << v.output_hash
            << ' ' << v.ws << ' ' << v.local << ' ' << v.shared << ' ' << v.commit << ' ' << v.min_limit
            << ' ' << v.max_limit << ' ' << v.peak_temp << ' ' << v.peak_power << ' ' << v.min_clock
            << ' ' << v.max_clock << ' ' << v.ac_start << ' ' << v.ac_end
            << ' ' << v.prompt_ms << ' ' << v.load_ms << ' ' << v.init_ms << ' ' << row.limit << ' ' << row.temp;
    }
    auto text = out.str();
    if (text.size() > record_limit || config.size() > 4096) return false;
    DATA_BLOB plain{static_cast<DWORD>(text.size()), reinterpret_cast<BYTE*>(text.data())};
    Blob sealed;
    if (!CryptProtectData(&plain, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &sealed)
        || sealed.cbData > record_limit) return false;
    // One private staging name per store, protected by the exclusive writer.
    // An interrupted write never becomes a candidate.
    const auto temp = store / "pending.tmp";
    if (!DeleteFileW(temp.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) return false;
    auto raw = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return false;
    auto handle = own(raw);
    DWORD n{};
    if (!WriteFile(raw, sealed.pbData, sealed.cbData, &n, nullptr) || n != sealed.cbData || !FlushFileBuffers(raw))
        return false;
    handle.reset();
    return MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE;
}

ProfileList list_profiles(fs::path root) {
    const auto base = history_root(root);
    ProfileList list;
    if (base.empty()) throw std::runtime_error("Expected local profile storage.");
    auto folder = base / "profiles4";
    LookupTimes times;
    for (const auto& id : inventory(folder, list.truncated))
        list.entries.push_back(read_record(folder, id, times).info);
    return list;
}

bool remove_profile(const fs::path& root, std::string_view id) {
    const auto base = history_root(root);
    if (base.empty() || !valid_id(id)) return false;
    const auto store = base / "profiles4";
    if (!safe_dir(store)) return false;
    auto guard = writer(store);
    if (!guard) return false;
    auto path = store / (std::string(id) + ".dat");
    const auto attrs = GetFileAttributesW(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))
        && DeleteFileW(path.c_str());
}

int profile_command(int argc, wchar_t** argv) {
    fs::path root;
    if (argc >= 5 && std::wstring_view(argv[argc-2]) == L"--history") {
        root = argv[argc-1];
        if (root.empty()) return 1;
        argc -= 2;
    }
    const std::wstring_view op = argc > 2 ? argv[2] : L"";
    const bool clear = op == L"clear" && argc == 4 && std::wstring_view(argv[3]) == L"--yes";
    const bool remove = op == L"remove" && argc == 5 && std::wstring_view(argv[4]) == L"--yes";
    const bool show = op == L"show" && argc == 4;
    if (!(clear || remove || show || (op == L"list" && argc == 3)))
        throw std::runtime_error("Use profiles list, show ID, remove ID --yes or clear --yes. Optional --history DIR last.");
    std::string id;
    if (remove || show) {
        const std::wstring_view arg = argv[3];
        if (arg.size() != 80 || arg.find_first_not_of(L"0123456789abcdef") != arg.npos) return 1;
        for (auto ch : arg) id.push_back(static_cast<char>(ch));
    }
    if (remove) return remove_profile(root, id) ? 0 : 1;
    const auto list = list_profiles(root);
    if (list.truncated) throw std::runtime_error("Inventory exceeded limits or was inaccessible.");
    for (const auto& p : list.entries) {
        if (clear) {
            if (!remove_profile(root, p.id)) throw std::runtime_error("Clear interrupted. Inspect remaining profiles.");
            continue;
        }
        if (show && p.id != id) continue;
        std::cout << p.id << " " << state_name(p.state) << " samples=" << p.observations.size() << '\n';
        if (!show) continue;
        if (p.state == ProfileState::invalid || p.state == ProfileState::obsolete) return 1;
        std::cout << "Schema 4 created_utc_seconds=" << p.created << '\n' << p.configuration << '\n';
        double total{}, low = p.observations.front().total_ms, high{};
        for (const auto& s : p.observations) {
            low = std::min(low, s.total_ms);
            high = std::max(high, s.total_ms);
            total += s.total_ms;
            std::cout << "first_ms=" << s.first_ms << " load_ms=" << s.load_ms << " prompt_ms=" << s.prompt_ms
                      << " decode_ms=" << s.decode_ms << " total_ms=" << s.total_ms << " peak_ws=" << s.ws
                      << " peak_commit=" << s.commit << " local=" << s.local << " shared=" << s.shared
                      << " peak_deciC=" << s.peak_temp << " limit_mW=" << s.min_limit << ".." << s.max_limit << '\n';
        }
        std::cout << "Accepted trial time " << total << " ms. Completion range " << low << " to " << high
                  << " ms. Check the current request with run --profile-check.\n";
        return 0;
    }
    std::cout << (clear ? "Cleared " : "Found ") << list.entries.size()
              << " optimization profiles. Legacy calibration files are preserved.\n";
    return show ? 1 : 0;
}
} // namespace miqos::execution
