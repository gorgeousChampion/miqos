#include "tuning.hpp"
#include <wincrypt.h>

#include <array>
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
    return sha256(out.str());
}

struct Blob : DATA_BLOB {
    Blob() : DATA_BLOB{} {}
    ~Blob() { LocalFree(pbData); }
};

std::optional<opt::Sample> read_sample(const fs::path& path, const std::string& id) {
    auto raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (raw == INVALID_HANDLE_VALUE) return {};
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
          >> s.prompt_ms >> s.load_ms >> s.init_ms)
        || !in.eof() || binding != id || created > timestamp() || created < timestamp() - 7*86400) return {};
    s.historical = true;
    return s;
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
            << int(g.deployment) << ' ' << g.telemetry.max_bandwidth_bps.value_or(0) << ' '
            << g.telemetry.enforced_mw.value_or(0) << ' ' << g.telemetry.temperature_deci_c.value_or(0)/100;
    return sha256(out.str());
}

History open_history(const Options& o, const HardwareProfile& hw, const Request& r, const Model& model,
                     HANDLE file, const Cancel& abort, bool create) {
    if (!o.persist || !hw.ac_power || !hw.cpu.max_mhz || !hw.cpu.limit_mhz) return {};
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
    if (!create && !fs::is_directory(root, ec)) return {};
    std::ostringstream input;
    input << "miqos-2 " << operating_identity(hw) << ' ' << int(r.task) << ' ' << int(r.priority)
          << ' ' << int(r.limits.responsiveness) << ' ' << r.limits.ram.cap_bytes << ' ' << r.limits.ram.reserve_bytes
          << ' ' << r.limits.gpu.cap_bytes << ' ' << r.limits.gpu.reserve_bytes << ' ' << r.reserve_cores
          << ' ' << o.tokens << ' ' << model.info.file_bytes << ' ' << o.telemetry << ' '
          << sha256({reinterpret_cast<const char*>(o.prompt.data()), o.prompt.size()*sizeof(wchar_t)});
    // Check the bucket first so an ordinary Instant miss never scans model weights.
    const auto bucket = root / sha256(input.str());
    if (!create && (!fs::is_directory(bucket, ec) || fs::is_empty(bucket, ec) || ec)) return {};
    wchar_t exe[32768]{};
    const auto n = GetModuleFileNameW(nullptr, exe, 32768);
    if (!n || n >= 32768) return {};
    auto binary = own(CreateFileW(exe, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
    const auto build = digest(binary.get(), abort);
    const auto revision = model.revision.empty() ? digest(file, abort) : model.revision;
    if (build.empty() || revision.empty()) return {};
    if (create) fs::create_directories(bucket, ec);
    if (ec) return {};
    return {bucket, sha256(input.str() + " " + revision + " " + build)};
}

void History::restore(opt::Space& space, const HardwareProfile& hw, const ResourcePolicy& limits,
                      const Cancel& abort) const {
    if (identity.empty()) return;
    const auto resources = budget_resources(hw, limits);
    for (auto& c : space.candidates) {
        if (abort()) break;
        if (c.plan.key.luid) {
            bool known = false;
            for (const auto& g : hw.gpu.adapters)
                if (g.adapter_luid == c.plan.key.luid && g.driver_version && g.telemetry.enforced_mw &&
                    g.telemetry.temperature_deci_c) known = true;
            if (!known) continue;
        }
        const auto id = key(*this, c);
        for (int i = 0; i < 3; ++i) {
            const auto slot = id + std::to_string(i);
            auto s = read_sample(directory / (slot + ".dat"), slot);
            if (!s || !opt::acceptable(c, *s, space.tokens) || s->commit > limits.ram.cap_bytes ||
                !resources.fits({s->ws, s->local, s->shared, c.plan.key.luid})) break;
            c.samples.push_back(*s);
        }
    }
}

bool History::save(const opt::Candidate& c, const opt::Sample& s) const {
    if (identity.empty() || c.samples.size() >= 3) return false;
    const auto id = key(*this, c) + std::to_string(c.samples.size());
    std::ostringstream out;
    out << std::setprecision(17) << id << ' ' << timestamp() << ' ' << s.first_ms << ' ' << s.total_ms
        << ' ' << s.decode_ms << ' ' << s.input << ' ' << s.output << ' ' << s.output_hash
        << ' ' << s.ws << ' ' << s.local << ' ' << s.shared << ' ' << s.commit << ' ' << s.min_limit
        << ' ' << s.max_limit << ' ' << s.peak_temp << ' ' << s.peak_power << ' ' << s.min_clock
        << ' ' << s.max_clock << ' ' << s.ac_start << ' ' << s.ac_end
        << ' ' << s.prompt_ms << ' ' << s.load_ms << ' ' << s.init_ms;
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
