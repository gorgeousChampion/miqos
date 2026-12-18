# Post-release research

These opportunities are outside the frozen V1 roadmap. Reassess maintenance,
licensing, supported hardware, resource safety, quality and measured benefit
before scheduling any work after release.

- SSD-backed expert streaming and three-tier VRAM/RAM/SSD optimization.
  Potential references include [Swap-MoE](https://github.com/ek15072809/Swap-MoE)
  and [qwen3.8flashnext-ssdstreaming](https://github.com/neutron42-jp/qwen3.8flashnext-ssdstreaming).
  Both are unevaluated research candidates.
- Dynamic expert caching and predictive expert prefetching.
- TurboQuant integration and advanced mixed-precision expert quantization.
- DirectStorage and GPUDirect Storage.
- Speculative decoding.
- Experimental specialized inference engines.
- Additional operating systems and hardware platforms.
