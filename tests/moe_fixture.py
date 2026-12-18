"""Tiny synthetic executable MoE with deterministic F32 weights. No training data."""
import math
from pathlib import Path
from random import Random
import struct
import sys


def pack(fmt, *args):
    return struct.pack("<" + fmt, *args)


def text(s):
    data = s.encode()
    return pack("Q", len(data)) + data


def create(path, arch="olmoe"):
    fields, tensors = [], []
    payload = bytearray()
    rng = Random(2026)

    def field(key, kind, value):
        fields.append(text(key) + pack("I", kind) + value)

    for key, label in (("general.name", "Synthetic Instruct"), ("general.architecture", arch),
                       ("general.license", "mit"), ("tokenizer.ggml.model", "llama")):
        field(key, 8, text(label))
    field("general.file_type", 4, pack("I", 0))
    for key, value in [("context_length", 512), ("embedding_length", 128), ("block_count", 2),
                       ("attention.head_count", 2), ("attention.head_count_kv", 2),
                       ("feed_forward_length", 128), ("expert_count", 4), ("expert_used_count", 2)]:
        field(arch + "." + key, 4, pack("I", value))
    if arch.startswith("qwen"):
        field(arch + ".expert_feed_forward_length", 4, pack("I", 128))
    if arch == "qwen2moe":
        field(arch + ".expert_shared_feed_forward_length", 4, pack("I", 128))
        field(arch + ".expert_shared_count", 4, pack("I", 1))
    field(arch + ".attention.layer_norm_rms_epsilon", 6, pack("f", 1e-5))
    vocab = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    vocab += [chr(i) for i in range(33, 127)] + ["\u2581"]
    field("tokenizer.ggml.tokens", 9, pack("IQ", 8, len(vocab)) + b"".join(map(text, vocab)))
    field("tokenizer.ggml.scores", 9, pack("IQ", 6, len(vocab)) + bytes(len(vocab)*4))
    types = [2, 3, 3] + [6]*256 + [1]*95
    field("tokenizer.ggml.token_type", 9, pack("IQ", 5, len(types)) + pack("i"*len(types), *types))

    def tensor(name, *dims):
        tensors.append(text(name if name.endswith(".bias") else name + ".weight") + pack("I", len(dims)) + pack("Q"*len(dims), *dims)
                       + pack("IQ", 0, len(payload)))
        for _ in range(math.prod(dims)):
            payload.extend(pack("f", 1 if len(dims) == 1 else rng.uniform(-0.08, 0.08)))

    tensor("token_embd", 128, len(vocab))
    tensor("output_norm", 128)
    tensor("output", 128, len(vocab))
    for i in range(2):
        b = f"blk.{i}."
        for name in ("attn_norm", "ffn_norm"):
            tensor(b + name, 128)
        if arch in ("olmoe", "qwen3moe"):
            for name in ("attn_q_norm", "attn_k_norm"):
                tensor(b + name, 128 if arch == "olmoe" else 64)
        if arch == "qwen2moe":
            for name in ("attn_q.bias", "attn_k.bias", "attn_v.bias"):
                tensor(b + name, 128)
            tensor(b + "ffn_gate_inp_shexp", 128)
            for name in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                tensor(b + name, 128, 128)
        for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
            tensor(b + name, 128, 128)
        tensor(b + "ffn_gate_inp", 128, 4)
        for name in ("ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"):
            tensor(b + name, 128, 128, 4)
    data = b"GGUF" + pack("IQQ", 3, len(tensors), len(fields)) + b"".join(fields + tensors)
    path.write_bytes(data + bytes(-len(data) % 32) + payload)


if __name__ == "__main__":
    create(Path(sys.argv[1]), *sys.argv[2:])
