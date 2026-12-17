"""Frozen before 6C.2 validation. Each independent launch has its own model lifetime."""
REPEATS = 3
STORIES = {
    "short": "One sunny morning, a little rabbit",
    "long": ("A little girl and her brother walked down to the river with a red basket. "
             "They hoped to find a smooth stone for their mother. A small bird flew over "
             "the water and landed on a branch. The children were very quiet. Then they "
             "heard a soft sound behind the tall grass. When they looked inside, they saw"),
}
SHORT = ("Derive a formula for the sum of the first n odd positive integers. Give a proof "
         "by induction and another using a square diagram. Work through the steps carefully. "
         "Solution:")
LONG = ("Notes for a lesson on odd integers.\n" +
        "".join(f"Example {i}: add {2*i-1} to {i-1} squared to get {i*i}. Explain this step.\n"
                for i in range(1, 49)) + SHORT)
WARMUP = "Explain the distributive property of multiplication over addition using examples. Solution:"
# (context, outputs, RAM MiB, GPU MiB, Quick seconds, Deep seconds)
CPU = (128, 16, 1536, 0, 6, 10)
GPU = (4096, 32, 8192, 7000, 22, 45)
MODES = ("instant", "quick", "deep", "history")
MANUAL = {"cpu": ("cpu4", "cpu8", "cpu23"), "gpu": ("cuda8", "vulkan8")}
# Variants are separate resident probes. 128/128, FP16 device KV unless overridden.
RESIDENT = {
    "cuda": {}, "vulkan": {"backend": "vulkan"}, "micro": {"micro": 64},
    "flash": {"flash": True}, "keys": {"backend": "vulkan", "q8": True},
    "split": {"gpu": 5000},
}
SERVERS = ("direct-cuda", "direct-vulkan", "controlled", "default")
RESIDENT_TOKENS = 96
SEED = 61217
