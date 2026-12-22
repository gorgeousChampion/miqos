# Inspecting a GGUF file

After [building Miqos](../README.md#build-on-windows), pass a local path to the CLI.
Paths with spaces and Unicode characters are supported on Windows.

```powershell
.\build\dev\Release\miqos.exe inspect ".\models\example.gguf"
```

Inspection runs independently of hardware discovery. It does not load an
engine, enumerate GPUs, download files or follow paths from metadata.
The [C++ API](../include/gguf.hpp) accepts a path or seekable binary stream.
It returns an inspection or a structured I/O, malformed, unsupported or
resource-limit error. The command returns nonzero on error. A successful
inventory can still include notes about missing or unsupported features.

## Reading the results

- **Declarations** include architecture, artifact type when present,
  conversion recipe (`general.file_type`), quantization version and training
  context. File type and individual tensor type use different ID spaces.
  A Q4_K_M file can contain several tensor encodings. Without a declared
  recipe the reader reports the histogram and leaves the recipe unspecified.
- **Measured or computed exactly for this file** are file length, tensor
  data offset, dimensions, stored element counts and encoded payload bytes
  under the recognized GGML block layouts. Each row must contain whole
  blocks. Payload excludes alignment padding, metadata, and runtime buffers.
  The reader checks directory declarations against file length without
  decoding or verifying the payload. The element count is a parameter
  proxy. Tied weights, auxiliary tensors and adapters can change the
  relationship to unique learned parameters.
- **Split metadata** includes the zero-based shard index, count and optional
  declared total tensor count. The CLI uses one-based numbering. Totals
  describe only the selected file unless the caller passes all ordered
  paths with `inspect --shards` or `recommend --shards`. Continuations can
  omit architecture. See [MoE and shard inspection](moe.md) for aggregation,
  validation limits and per-block routed, shared and dense byte summaries.
- **Estimates** use the declared attention dimensions. For a single dense
  sequence with FP16 keys and values, bytes per token are
  `2 × layers × KV heads × (key width + value width)`. Missing KV heads
  default to attention heads. Missing head widths default to embedding
  length divided by attention heads when integral. The helper multiplies
  by a requested token count only within the declared context and without
  overflow. Training context is not a measured memory limit.
- KV estimates cover `llama`, `qwen2`, `qwen3`, `qwen2moe` and `qwen3moe` with usable
  scalar dimensions. Unknown architectures, per-layer dimensions, declared
  non-model artifacts, sliding windows, empty inventories and incomplete
  shard sets do not receive that estimate. The approximation excludes batching,
  allocator overhead, cache padding, model mapping, runtime workspaces and
  engine-specific behavior. The separate [planner](recommendations.md)
  requires additional evidence for placement. Neither promises loadability.
- For planning the reader also records the tokenizer type, vocabulary count,
  feed-forward and expert widths, total and active expert counts and model
  labels. Optional name, fine-tuning, tokenizer and license labels must be
  printable ASCII and at most 256 bytes. Other values are discarded. The
  strings and tokenizer entries are untrusted declarations.

## Reader limits

The implementation follows the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
and uses [llama.cpp's published block sizes and IDs](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py).
There is no runtime dependency on either project. It accepts little-endian
versions 2 and 3, one to four positive dimensions, printable ASCII identifiers
without spaces, and power-of-two alignment of at least eight bytes (default
32). It expects aligned consecutive tensor offsets in directory order,
as in the [GGML reader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp).
Unsupported versions, nested arrays, unknown type IDs and non-contiguous
layouts return explicit errors. Unknown keys with supported value encodings
are skipped. It does not validate tokenizer content, every optional key,
padding contents or tensor semantics for an inference backend.

| Work limit | Maximum |
|---|---:|
| Directory before tensor alignment padding | 128 MiB |
| Metadata entries | 65,536 |
| Combined metadata key bytes | 4 MiB |
| Array elements across all metadata | 4,194,304 |
| Tensors | 100,000 |
| Bytes per key / architecture or artifact type / tensor name | 65,535 / 128 / 64 |

These are local inspection limits. String values outside the inventory are
consumed or skipped without allocating storage proportional to their
declared length. The stream implementation and OS can read ahead. No
tensor-sized buffer is requested. Revalidate any file that changes before
use. See [benchmark 005](benchmarks/005-gguf.md) for synthetic checks and
[validation 006](benchmarks/006-real-gguf.md) for two independent GGUFs.
