"""015 freeze. Do not use these requests for tuning."""
BUILD = "93a8fca0426f60b47ac2d97b3e3ddcf5a9eb2fc4"
CLI = "fdd67fbab12ed9bcc9ce4b096054aac547ff014c113993a794a3f65c50dc20e6"
OLD = "477360d17632aadf5ced9db6fe80b8c7179e9ec39de3743521e40ee2fd5741cf"
PROBE = "4f7c8fbe8b478d71fa4fa1a0bdd40070d27044a3561c7ca01499a2a96b704128"
STORIES = "6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04"
QWEN = "7e03cee8c65b9ebf9ca14ddb010aca27b6b18e6c70f2779e94e7451d9529c091"
SEED = 6415
ROUNDS = 3
WARM = "Describe how to convert a fraction into a decimal using long division. Give several detailed examples."
ASK = "Why is the product of three consecutive integers always divisible by six? Show each step and give two examples. Proof:"
DOC = ("Inventory audit. Each record contains a crate number, units shipped and units returned.\n" +
       "".join(f"Crate {i}: shipped {11*i+7}, returned {i%7}. Check each entry.\n" for i in range(1, 65)) +
       "Using the ledger above, write a Python function that parses all records, validates the crate "
       "numbers and computes the total net units. Explain the arithmetic and include tests. Python code:")
# kind, raw prompt, context, output, RAM MiB, GPU MiB, objective
WORK = {
    "tale": ("cpu", "Milo opened the blue box and found a tiny", 128, 16, 1536, 0, "generation"),
    "story": ("cpu", "The wind blew hard all night. In the morning, two friends went to the "
              "beach to see what the waves had left on the sand. They found a little wooden "
              "boat with a yellow sail. A note was tied to the sail. It said", 128, 32, 1536, 0, "generation"),
    "ask": ("gpu", ASK, 4096, 32, 8192, 7000, "balanced"),
    "ledger": ("gpu", DOC, 4096, 80, 8192, 7000, "balanced"),
    "cap": ("gpu", ASK, 4096, 32, 8192, 3500, "balanced"),
}
REF = {"cpu": ("cpu4", "cpu8", "cpu23"), "gpu": ("cuda8", "cuda23", "vulkan8"),
       "cap": ("cuda8", "cuda23")}
TARGET = {"instant": 15, "quick": 8, "deep": 3, "history": 3}
SERVERS = ("controlled", "default", "direct-cuda", "direct-vulkan")
PROBES = ("cuda8", "cuda23", "vulkan8")
RESIDENT_OUTPUT = 80
