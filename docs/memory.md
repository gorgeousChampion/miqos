# Live memory and resource limits

Miqos takes a single read-only snapshot. It does not allocate a model, make
a Windows memory reservation, change a driver setting or poll in the
background. The CLI prints estimates in whole MiB rounded down. The core
compares integer byte counts.

## Try it

Run from a [built checkout](../AGENTS.md).

```powershell
.\build\dev\Release\miqos.exe
.\build\dev\Release\miqos.exe --live
.\build\dev\Release\miqos.exe --ram-mib 4096 --gpu-mib 6144 --reserve-ram-mib 512 --reserve-gpu-mib 256 --mode responsive
.\build\dev\Release\miqos.exe --nvml --ram-mib 4096 --gpu-mib 6144
```

- **Default** reads RAM, adapter capacities and Windows adapter-wide usage.
  It skips process budget queries and NVIDIA initialization.
- **`--live`** or a positive GPU cap requests Windows process budgets.
  **`--nvml`** additionally requests NVIDIA memory information. Live requests
  can wake discrete GPUs and delay the snapshot.
- **Caps** are the most inference may use. Both start at zero. A GPU cap
  applies to each alternative individually. Integrated GPU use also requires
  RAM authorization. **Reserves** start at zero and protect additional space
  for concurrent workloads beyond measured usage. Use whole non-negative
  MiB. `--help` lists options.
- **Mode** selects provisional safety margins. These are engineering defaults
  for planning. They do not guarantee foreground latency.

| Mode | RAM margin (MiB) | GPU margin (MiB) |
|---|---:|---:|
| responsive | 2048 | 1024 |
| balanced (default) | 1024 | 512 |
| throughput | 512 | 256 |

## How to interpret a snapshot

DXGI supplies adapter identity, dedicated video capacity, dedicated system
memory and a shared RAM limit. Dedicated capacity can differ from physical
VRAM. DXCore uses the same adapter LUID to [identify integrated and linked
adapters](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ne-dxcore_interface-dxcoreadapterproperty)
and [query dedicated and shared usage](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ne-dxcore_interface-dxcoreadapterstate).
Committed and resident counters describe overlapping usage. Do not add them.

For live requests DXCore reports the local and non-local OS budgets and
current usage for the calling process. Failed segment queries fall back to
[DXGI QueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo).
These budgets can change. The eventual engine process must check its own
budget again at launch. An integrated GPU can have a local budget backed by
system RAM. Non-local memory never enlarges the dedicated allowance.

The optional [NVML provider](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
loads `nvml.dll` from System32 only when requested and an eligible NVIDIA
adapter exists. It uses small Windows ABI declarations for PCI v3 and
memory v1. No vendor SDK, DLL or header ships with the code. The locally
ignored header is unnecessary. The provider enumerates NVML devices and
uses the Windows adapter LUID to obtain the PCI bus, device and function.
It requires a unique match on both sides and matching vendor and product
IDs. Windows does not expose the domain in this query. Incomplete NVML
enumeration or ambiguous addresses prevent unsafe matches. Handle lookup
can initialize devices. Miqos balances initialization and releases its
library reference. Windows can keep the DLL mapped after shutdown.

Since 6E the CLI keeps the live Windows snapshot in the parent. Optional
vendor discovery runs in a single-use copy of the same executable. It
receives only a bounded shared mapping through the inherited handle list.
The parent assigns a suspended child to a kill-on-close job limited to
one process and 128 MiB of process commit, then resumes it. A five-second
wait limit, exit status and adapter checks protect the result. Failure
leaves Windows data available with a warning. Missing vendor data can
disqualify calibration. Inference telemetry stays within the isolated
worker. There is no standing helper or polling loop. With `--details`,
the parent samples the temporary pair every 5 ms during that call.
See [024](benchmarks/024-profiles.md) for retained and concurrent usage.

NVML provides device total, used (including reserved) and free bytes.
Windows manages allocations under WDDM. These readings can differ from
adapter residency and never increase an existing Windows limit. A missing
DLL, unsupported operation, invalid result or failed match leaves Windows
data intact. Warnings identify the operation, error domain and numeric code.
Adapter enumeration completeness is independent of memory query success.

## Budget calculation

1. Limit RAM headroom to available physical RAM, bounded by total RAM.
2. For each single-node adapter subtract process usage from its local OS
   budget, flooring at zero. Never pool different adapters.
3. On discrete GPUs intersect that result with DXGI dedicated capacity,
   capacity less the larger of dedicated committed and resident bytes when
   measured, and NVML free bytes when available. Require at least one
   adapter-wide usage source.
4. On integrated GPUs intersect the local result with available RAM and
   the remaining shared limit after the larger shared usage counter. Never
   subtract resident shared pages again from available physical RAM.
5. For each resource subtract the extra reserve and mode margin with
   saturation, then take the smaller of that result and the cap. For an
   integrated placement, host plus GPU bytes must also fit the RAM cap and
   available RAM after both reserves and the RAM margin. Use
   `miqos::Resources::fits` to check the combination.
6. Treat missing essential data, unknown adapter type or unknown/multiple
   physical nodes as unavailable for GPU placement. Raw readings for
   linked groups cover node zero only. A measured zero remains distinct
   from an unknown estimate. CPU-only planning still works.

A snapshot cannot prevent later allocations by other programs. Recompute
from fresh measurements before placement and after resource changes.
These are planning limits. Enforcement during inference belongs to the
future engine integration.

## One placement per estimate

`MemoryRequest` specifies disjoint host, local GPU and non-local GPU bytes
for one adapter LUID. Use additional bytes only. Do not include host-backed
GPU allocations twice or sum alternative placements. On integrated GPUs,
local bytes consume RAM and non-local requests are rejected. On discrete
GPUs, non-local bytes consume both the GPU allowance and the remaining
host RAM allowance. They are also limited by the non-local OS budget less
process use and the shared ceiling less adapter usage. Missing shared
measurements prohibit non-local placement. No automatic spill is assumed.

`fits` evaluates a plan for the measuring process. `fits_in_engine` requires
the expected different PID and a fresh engine snapshot, and checks both
plans separately. The engine must take its own measurements with the same
policy before allocation. The caller must ensure freshness and identity.
There is no live engine or cross-process transport yet. See the
[correctness review](benchmarks/004-memory-review.md).
