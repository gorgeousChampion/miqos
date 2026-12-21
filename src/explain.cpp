#include "recommend.hpp"

#include <iomanip>
#include <sstream>

namespace miqos::planning {
namespace {
std::string size(Bytes n) {
    // Display a conservative whole MiB, even for small components.
    return std::to_string(n / mib + (n % mib != 0)) + " MiB";
}
} // namespace

std::string explain(const Plan& p, const Request& request, bool technical, bool optimized) {
    const auto& k = p.key;
    const auto& use = p.allocation;
    const auto& c = p.costs;
    std::ostringstream out;
    out << p.model << " (" << p.quantization << ") with " << k.backend << '\n';
    out << p.evidence << '\n';
    if (p.target == Target::external)
        out << "External recommendation only. Miqos cannot install or launch this application.\n";
    if (optimized)
        out << "The selected model, minimum context and resource reservations are preserved.\n";
    else if (request.priority == Priority::quality)
        out << "Quality preference favors a full-precision cache, higher weight precision and more stored parameters.\n";
    else if (request.priority == Priority::speed)
        out << "Speed preference favors matched timings when available, then GPU placement as a rough guide.\n";
    else
        out << "Balanced preference favors a standard cache, useful context and model precision.\n";
    if (p.weight_bits < 16)
        out << "Compressed weights save memory and can lose some accuracy. Task quality is untested.\n";
    if (!k.luid) {
        out << "Use the CPU. This leaves the GPU available for other apps.\n";
    } else {
        out << "Use " << p.device << " for " << k.gpu_layers << " of " << k.layers << " blocks. ";
        if (p.integrated) out << "It shares your system memory.";
        else if (k.gpu_layers < k.layers || !k.output_on_device || k.cpu_expert_layers)
            out << "Splitting work saves video memory but adds transfers.";
        else out << "Keeping all blocks on the GPU reduces transfers but uses more video memory.";
        out << '\n';
    }
    if (p.moe) out << "Static MoE. Keep routed experts from the first " << k.cpu_expert_layers
                   << " blocks on the CPU. All stored experts count toward memory.\n";
    if (p.routing && p.routing->copy_commit > request.limits.ram.cap_bytes)
        out << "The copy scenario exceeds the current worker private commit cap including graphics backing.\n";
    out << "Allow " << k.context << " tokens per conversation, including the reply, for "
        << k.sequences << (k.sequences == 1 ? " conversation." : " simultaneous conversations.")
        << " Use " << k.threads << " CPU threads.\n";
    if (k.context < request.preferred_context) out << "The plan meets your required context but falls short of the preferred length.\n";
    out << "Cache " << k.cache << " in " << (!k.cache_on_device ? "RAM" :
        k.gpu_layers == k.layers ? "GPU memory" : "RAM and GPU memory by block") << ". ";
    if (p.advanced) out << "Experimental " << k.technique << ". Quality and retrieval are unvalidated.";
    else out << "This avoids additional cache quantization.";
    out << '\n';
    const auto shared = p.integrated ? use.local_bytes : use.non_local_bytes;
    out << "Estimated RAM " << size(use.host_bytes + shared);
    if (p.integrated) out << " including " << size(shared) << " for graphics";
    else if (k.luid) out << " including " << size(shared) << " shared, plus " << size(use.local_bytes) << " VRAM";
    out << ". Highest estimated budget use " << std::fixed << std::setprecision(1) << p.pressure * 100 << "%.\n";
    if (p.pressure > 0.8) out << "There is little room for changes in other apps. Recheck before use.\n";
    out << "Model download " << (p.download_bytes ? size(p.download_bytes) : "0 MiB (already local)")
        << ". ";
    if (p.file_bytes) out << "File size " << size(*p.file_bytes) << ". ";
    out << "Requires " << p.dependency;
    if (p.dependency_download) out << " (about " << static_cast<double>(*p.dependency_download) / 1e6 << " MB if absent)";
    else out << " (download size unknown)";
    out << (optimized ? ".\n" : ". Installation has not been checked.\n");
    out << (p.status == Support::validated ? "Validated" : "Experimental")
        << " plan.";
    if (!optimized) {
        out << " Confidence " << (p.status == Support::validated && p.measured ? "higher" :
                                        p.measured ? "moderate" : "low") << ". ";
        if (p.measured) out << "Matched " << p.measured->trials << " trials from " << p.measured->source << ".";
        else out << "No matching speed measurements.";
    }
    out << " Recheck budgets in the engine process before loading.\n";
    if (technical) {
        if (k.power.ac) out << "  Power " << (*k.power.ac ? "AC" : "battery") << '\n';
        if (k.power.gpu_limit_mw) out << "  Enforced GPU power limit " << *k.power.gpu_limit_mw << " mW\n";
        out << "  Build " << k.build << ", architecture " << p.architecture << ", " << k.technique
            << ", minimum weight precision " << p.weight_bits << " bits\n"
            << "  Estimated bytes (host / device)\n"
            << "  weights " << c.host_weights << " / " << c.device_weights
            << ", KV " << c.host_cache << " / " << c.device_cache << '\n'
            << "  KV rotation in buffers " << c.host_rotation << " / " << c.device_rotation
            << ", host tables " << c.rotation_tables << '\n'
            << "  buffers " << c.host_buffers << " / " << c.device_buffers
            << ", engine " << c.host_engine << " / " << c.device_engine
            << ", non-local " << c.non_local << '\n';
        if (p.routing) {
            const auto& r = *p.routing;
            out << "  Routed " << r.selected << " of " << r.experts << " per block, stored elements "
                << p.parameters << ", active element proxy " << r.active_elements << '\n'
                << "  Resident routed weights " << r.host_routed << " / " << r.device_routed
                << ", logical active weights per token " << r.host_active << " / " << r.device_active << '\n'
                << "  Activation transfer proxy " << r.transfer_bytes << " bytes/token over "
                << r.crossings << " crossings. Routing reuse, paging and throughput unknown.\n"
                << "  Copy scenario host weights " << r.pageable_weights << " (assumed pageable), "
                << "shared staging " << r.staging << " (potentially pinned). Commit envelope "
                << r.copy_commit << " including graphics backing.\n"
                << "  Hypothetical mmap virtual " << r.mapped_virtual << ", file-backed host weights "
                << r.file_backed_host << ", commit envelope " << r.mapped_commit
                << ". No physical memory discount.\n";
            if (const auto spec = static_placement(p))
                out << "  b13361 n_gpu_layers " << spec->n_gpu_layers << ", static CPU overrides "
                    << spec->cpu_patterns.size() << ". Shared branches follow block placement.\n";
        }
        if (p.target != Target::external) out << "  Planned microbatch at most 128 tokens\n";
        if (k.luid) out << "  Adapter LUID 0x" << std::hex << *k.luid << std::dec
                        << ", output projection on " << (k.output_on_device ? "GPU" : "CPU") << '\n';
        if (p.measured) out << "  Matched median first token / completion (us) "
                            << p.measured->median_first_token_us << " / " << p.measured->median_completion_us << '\n';
    }
    return out.str();
}

} // namespace miqos::planning
