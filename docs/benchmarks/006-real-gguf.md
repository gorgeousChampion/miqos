# Independent GGUF validation

16 December 2026. Windows 11 x64, Core i9-14900HX, 15.73 GiB usable RAM,
MSVC 19.44.35230. Ran the Release inspector and benchmark from Milestone 3
(3805bb1) before changing the reader. Only metadata was inspected. Neither
model was executed. The repository contains no weights.

| Field | Qwen2.5-Math-7B-Instruct | stories15M |
|---|---:|---:|
| Architecture / recipe | qwen2 / Q4_K_M | llama / Q4_0 |
| File bytes | 4,683,074,272 | 19,077,344 |
| Tensor data offset | 5,954,272 | 727,136 |
| Payload bytes | 4,677,120,000 | 18,350,208 |
| Tensors / stored elements | 339 / 7,615,616,512 | 57 / 24,407,712 |
| Blocks / embedding / attention heads | 28 / 3584 / 28 | 6 / 288 / 6 |
| KV heads | 4 | 6 inferred |
| Context tokens / dense FP16 KV bytes | 4096 / 234,881,024 | 128 / 884,736 |
| First inspection, ms | 15.631 | 1.851 |
| Warm median / p95, ms | 15.566 / 15.805 | 1.650 / 1.741 |
| Peak process working set, bytes | 4,616,192 | 4,497,408 |

The local Ollama manifests referenced the same [Bartowski Qwen file](https://huggingface.co/bartowski/Qwen2.5-Math-7B-Instruct-GGUF).
The model layer length and rounded 7.62B element count agree with Ollama.
The second model was downloaded with consent into the ignored build tree.
Its SHA-256 matched [ggml-org's published digest](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q4_0.gguf).
Its name is not a parameter count.

An independent Python struct walk of each header and tensor directory
confirmed dimensions, context, attention fields, counts, products of shapes,
and aligned data offsets. File length minus data offset matched the computed
payload in both examples. Qwen uses 141 F32, 169 Q4_K and 29 Q6_K tensors.
Individual block weights vary from 131,135,488 to 149,112,832 bytes.
The small file uses 13 F32, 43 Q4_0 and one Q8_0. These examples illustrate
why nominal bits per weight and equal-sized blocks are unsafe planning inputs.

To reproduce with an existing local copy, run `miqos inspect <path>` then
`gguf_benchmark <path>` from the Release build. Each benchmark reports the
first open and 20 subsequent opens with the [005 protocol](005-gguf.md).
OS cache state was uncontrolled. This checks the directory and published
metadata, not the correctness of the weights or inference quality.
