#include "gguf.hpp"
#include "gguf_fixture.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

using namespace fixture;
using namespace miqos::gguf;

#define CHECK(expr) do { if (!(expr)) { std::cerr << __LINE__ << " failed: " #expr "\n"; return EXIT_FAILURE; } } while (false)

static Result parse(const Bytes& data) {
    std::istringstream input(data);
    return inspect(input);
}

static bool fails(const Bytes& data, ErrorKind expected = ErrorKind::malformed) {
    const auto result = parse(data);
    const auto* error = std::get_if<Error>(&result);
    if (!error || error->kind != expected) {
        std::cerr << (error ? error->message : "Unexpected success") << '\n';
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const Bytes bytes = mixed();
    if (argc == 2) {
        std::ofstream fixture_file(argv[1], std::ios::binary);
        fixture_file << bytes;
        fixture_file.close();
        return fixture_file ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    std::istringstream stream(bytes);
    const auto result = inspect(stream);
    CHECK(std::holds_alternative<Inspection>(result));
    const auto& model = std::get<Inspection>(result);
    CHECK(model.architecture == "llama" && model.version == 3);
    CHECK(model.file_bytes == bytes.size() && model.data_offset == bytes.size() - 352);
    CHECK(static_cast<U64>(stream.tellg()) <= model.data_offset);
    CHECK(model.alignment == 64 && model.weight_bytes == 320 && model.stored_elements == 520);
    CHECK(model.tensors.size() == 2 && model.tensors[1].offset == 320);
    CHECK(model.tensors[0].bytes == 288 && model.tensors[0].encoding == "Q4_K");
    CHECK(model.tensors[1].bytes == 32 && model.tensors[1].encoding == "F32");
    CHECK(model.file_type && file_type_name(*model.file_type) == "Q4_K_M");
    CHECK(model.attention.context == 8192ULL && model.attention.kv_heads == 8ULL);
    CHECK(model.vocabulary == 2);
    const auto expert = std::get<Inspection>(parse(header(0, 9) + arch("qwen3moe") +
        field("general.name", 8, text("Example Instruct")) + field("general.finetune", 8, text("Math")) +
        field("general.license", 8, text("apache-2.0")) + field("tokenizer.ggml.model", 8, text("gpt2")) +
        field("qwen3moe.feed_forward_length", 4, u32(8192)) +
        field("qwen3moe.expert_feed_forward_length", 4, u32(2048)) +
        field("qwen3moe.expert_count", 4, u32(32)) + field("qwen3moe.expert_used_count", 4, u32(4))));
    CHECK(expert.name == "Example Instruct" && expert.finetune == "Math" && expert.license == "apache-2.0");
    CHECK(expert.tokenizer == "gpt2" && expert.experts == 32 && expert.active_experts == 4);
    CHECK(expert.feed_forward == 8192 && expert.expert_feed_forward == 2048);
    const auto unsafe = std::get<Inspection>(parse(header(0, 4) + arch() +
        field("general.name", 8, text("model\nInstruct")) + field("general.license", 8, text(Bytes(257, 'x'))) +
        field("general.finetune", 8, text("ok"))));
    CHECK(unsafe.name.empty() && unsafe.license.empty() && unsafe.finetune == "ok");
    CHECK(model.fp16_kv_bytes_per_token == 131072ULL && model.notes.empty());
    CHECK(model.fp16_kv_bytes(8192) == 1073741824ULL);
    CHECK(!model.fp16_kv_bytes(0) && !model.fp16_kv_bytes(8193));
    auto large = model;
    large.attention.context = std::numeric_limits<U64>::max();
    CHECK(!large.fp16_kv_bytes(*large.attention.context));
    for (std::size_t n = 0; n < bytes.size(); ++n) {
        CHECK(std::holds_alternative<Error>(parse(bytes.substr(0, n))));
    }

    const auto v2 = std::get<Inspection>(parse(header(0, 1, 2) + arch("newarch")));
    CHECK(v2.version == 2 && !v2.fp16_kv_bytes_per_token && !v2.notes.empty());
    const auto one = header(1, 1) + arch();
    const auto two = header(2, 1) + arch();
    const auto extra = header(0, 2) + arch();
    const auto shard = header(1, 3) + field("split.no", 2, integer(1, 2)) +
        field("split.count", 2, integer(2, 2)) + field("split.tensors.count", 5, u32(4));
    const auto part = std::get<Inspection>(parse(pad(shard + tensor("x", 8, {32}, 0)) + Bytes(34, 'x')));
    CHECK(part.split && part.split->index == 1 && part.split->count == 2);
    CHECK(part.weight_bytes == 34 && part.architecture.empty() && !part.fp16_kv_bytes_per_token);
    CHECK(fails(extra + field("split.no", 2, integer(0, 2))));
    CHECK(fails(header(0, 3) + arch() + field("split.no", 2, integer(2, 2)) +
                field("split.count", 2, integer(2, 2))));
    CHECK(fails(header(0, 0)));
    CHECK(fails("nope"));
    CHECK(fails(header(1, 1, 4), ErrorKind::unsupported));
    CHECK(fails(header(1, 1, 0x03000000), ErrorKind::unsupported));
    CHECK(fails(extra + arch()));
    CHECK(fails(extra + field("general.alignment", 4, u32(0))));
    CHECK(fails(extra + field("general.alignment", 4, u32(24)), ErrorKind::unsupported));
    CHECK(fails(extra + field("general.file_type", 8, text("Q4_K_M"))));
    CHECK(fails(extra + field("test", 55, ""), ErrorKind::unsupported));
    CHECK(fails(extra + field("test", 7, Bytes(1, 2))));
    CHECK(fails(extra + field("test", 9, u32(9) + u64(1)), ErrorKind::unsupported));
    constexpr U64 huge = std::numeric_limits<U64>::max();
    CHECK(fails(header(huge, 0), ErrorKind::limit));
    CHECK(fails(header(0, huge), ErrorKind::limit));
    CHECK(fails(header(0, 1) + u64(huge)));
    CHECK(fails(extra + field("test", 9, u32(8) + u64(huge)), ErrorKind::limit));
    CHECK(fails(extra + field("test", 8, u64(huge))));
    CHECK(fails(one + tensor("w", 99, {1}, 0), ErrorKind::unsupported));
    CHECK(fails(one + tensor("w", 0, {}, 0)));
    CHECK(fails(one + tensor("w", 0, {1, 1, 1, 1, 1}, 0)));
    CHECK(fails(one + tensor("w", 0, {0}, 0)));
    CHECK(fails(one + tensor("w", 0, {1ULL << 62, 8}, 0)));
    CHECK(fails(one + tensor("w", 0, {1ULL << 62}, 0)));
    CHECK(fails(one + tensor("w", 2, {16, 2}, 0))); // row must fit a block
    CHECK(fails(one + tensor("w", 0, {2}, 3)));
    CHECK(fails(one + tensor("w", 0, {2}, huge - 31), ErrorKind::unsupported));
    CHECK(fails(two + tensor("x", 1, {32}, 0) + tensor("y", 1, {2}, 32)));
    CHECK(fails(two + tensor("x", 1, {32}, 0) + tensor("x", 1, {2}, 64)));

    const auto attention = header(1, 6) + arch("qwen2") +
        field("qwen2.block_count", 4, u32(10)) +
        field("qwen2.embedding_length", 4, u32(512)) +
        field("qwen2.attention.head_count", 4, u32(8)) +
        field("qwen2.attention.key_length", 4, u32(32)) +
        field("qwen2.attention.value_length", 4, u32(64));
    const auto q = std::get<Inspection>(parse(pad(attention + tensor("x", 1, {1}, 0)) + "xx"));
    CHECK(q.fp16_kv_bytes_per_token == 15360ULL);
    const auto with_field = [&](const Bytes& more) {
        const auto directory = header(1, 7) + attention.substr(24) + more + tensor("w", 1, {1}, 0);
        return std::get<Inspection>(parse(pad(directory) + "xx"));
    };
    CHECK(!with_field(field("general.type", 8, text("adapter"))).fp16_kv_bytes_per_token);
    CHECK(!with_field(field("qwen2.attention.kv_lora_rank", 4, u32(128))).fp16_kv_bytes_per_token);
    CHECK(!with_field(field("qwen2.attention.sliding_window_pattern", 4, u32(4))).fp16_kv_bytes_per_token);
    CHECK(!with_field(field("qwen2.attention.sliding_window", 4, u32(128))).fp16_kv_bytes_per_token);
    CHECK(!with_field(field("qwen2.attention.head_count_kv", 4, u32(0))).fp16_kv_bytes_per_token);
    CHECK(!with_field(field("qwen2.attention.head_count_kv", 4, u32(3))).fp16_kv_bytes_per_token);
    CHECK(fails(header(1, 4) + arch() + field("llama.block_count", 10, u64(huge)) +
                field("llama.attention.head_count", 4, u32(1)) +
                field("llama.embedding_length", 4, u32(1)) + tensor("x", 0, {1}, 0)));
    CHECK(fails(header(1, 4) + arch() + field("llama.block_count", 4, u32(1)) +
                field("llama.attention.head_count", 4, u32(1)) +
                field("llama.embedding_length", 10, u64(huge)) + tensor("x", 0, {1}, 0)));
    const auto unsupported_fields = std::get<Inspection>(parse(extra +
        field("llama.attention.head_count", 9, u32(4) + u64(1) + u32(32))));
    CHECK(!unsupported_fields.notes.empty() && !unsupported_fields.fp16_kv_bytes_per_token);
    return EXIT_SUCCESS;
}
