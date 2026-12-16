#include "inspect_cli.hpp"
#include "gguf.hpp"

#include <cstdlib>
#include <iostream>
#include <map>

int inspect_file(const wchar_t* path) {
    using namespace miqos::gguf;
    const auto result = inspect(path);
    if (const auto* error = std::get_if<Error>(&result)) {
        const char* label = "Malformed GGUF";
        switch (error->kind) {
            case ErrorKind::io: label = "File error"; break;
            case ErrorKind::limit: label = "Inspection limit"; break;
            case ErrorKind::unsupported: label = "Unsupported GGUF"; break;
            case ErrorKind::malformed: break;
        }
        std::cerr << label << ": " << error->message << '\n';
        return EXIT_FAILURE;
    }
    const auto& info = std::get<Inspection>(result);
    std::cout << "GGUF v" << info.version << " - single-file inspection\n";
    if (!info.name.empty()) std::cout << "Model: " << info.name << '\n';
    if (!info.license.empty()) std::cout << "Declared license: " << info.license << '\n';
    if (info.artifact_type) std::cout << "Artifact type: " << *info.artifact_type << '\n';
    if (info.split) {
        std::cout << "Shard: " << info.split->index + 1 << " of " << info.split->count << '\n';
        if (info.split->total_tensors) {
            std::cout << "Declared total tensors across shards: " << *info.split->total_tensors << '\n';
        }
    }
    std::cout << "Architecture: " << (info.architecture.empty() ? "unknown" : info.architecture)
              << "\nDeclared quantization: ";
    if (info.file_type) {
        const auto name = file_type_name(*info.file_type);
        std::cout << (name.empty() ? "unknown" : name) << " (file type " << *info.file_type << ")\n";
    } else {
        std::cout << "unspecified\n";
    }
    if (info.quantization_version) std::cout << "Quantization version: " << *info.quantization_version << '\n';
    std::cout << "File bytes: " << info.file_bytes
              << "\nTensor data offset: " << info.data_offset
              << "\nTensors in file: " << info.tensors.size()
              << "\nStored elements (parameter proxy): " << info.stored_elements
              << "\nTensor payload bytes (no padding): " << info.weight_bytes << '\n';

    struct Totals { std::size_t count = 0; std::uint64_t bytes = 0; };
    std::map<std::string_view, Totals> types;
    for (const auto& tensor : info.tensors) {
        auto& totals = types[tensor.encoding];
        ++totals.count;
        totals.bytes += tensor.bytes;
    }
    for (const auto& [name, totals] : types) {
        std::cout << "  " << name << ": " << totals.count << " tensors, " << totals.bytes << " bytes\n";
    }

    const auto show = [](const char* label, std::optional<std::uint64_t> value) {
        std::cout << label << ": " << (value ? std::to_string(*value) : "unknown") << '\n';
    };
    const auto& a = info.attention;
    show("Declared context (tokens)", a.context);
    show("Blocks", a.layers);
    show("Feed-forward width", info.feed_forward);
    show("Vocabulary entries", info.vocabulary);
    if (info.experts) {
        show("Experts", info.experts);
        show("Experts per token", info.active_experts);
        show("Expert width", info.expert_feed_forward);
    }
    show("Embedding length", a.embedding);
    show("Attention heads", a.heads);
    show("Declared KV heads", a.kv_heads);
    show("Declared key length", a.key_length);
    show("Declared value length", a.value_length);
    show("Estimated dense FP16 KV bytes/token", info.fp16_kv_bytes_per_token);
    if (a.context) show("Estimated FP16 KV bytes at declared context", info.fp16_kv_bytes(*a.context));
    for (const auto& note : info.notes) std::cout << "Note: " << note << '\n';
    return std::cout.flush() ? EXIT_SUCCESS : EXIT_FAILURE;
}
