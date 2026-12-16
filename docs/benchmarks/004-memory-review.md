# Milestone 2 correctness review

16 December 2026, revision 1e03adb plus the changes in this commit.
Same laptop, Windows build, drivers, MSVC and SDK as [003](003-memory-budgets.md).
Nine tests passed in each of Debug and Release.

## Scope of memory readings

- Microsoft defines [DXGI capacities](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc1) including an upper
  limit on shared system memory. [DXGI budgets](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo) and
  [DXCore budgets](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ns-dxcore_interface-dxcoreadaptermemorybudget)
  apply to the calling application. Subtract its usage once.
- [DXCore adapter state](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ne-dxcore_interface-dxcoreadapterstate) distinguishes adapter-wide
  committed and resident bytes from process-specific usage. Use the larger
  counter for the corresponding capacity check. Existing shared residency
  is already reflected in available physical RAM.
- [NVML v1](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlMemory__t.html) used bytes include device reservations.
  [NVIDIA's WDDM notes](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) explain why device free
  space alone cannot establish a process budget.
- Regression cases cover the previously unrepresentable discrete shared
  allocation, mixed integrated and host allocations, missing segment data,
  overflow, same-process reuse, stale PID mismatches and smaller engine
  budgets. See [memory accounting](../memory.md).

## Cleanup

Run `build/review/Release/nvml_lifecycle.exe` after configuring and building
with tests enabled. In this single-process diagnostic, the DLL was initially
absent. Ten successive probes returned valid readings, successful shutdown
and successful [FreeLibrary](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-freelibrary).
After every call the DLL remained mapped, but a device-count query returned
NVML_ERROR_UNINITIALIZED. The diagnostic releases its own temporary module
reference. Handles rose from 118 to 144 and stayed at 144. Private commit
rose from 1,839,104 to 22,142,976 bytes and remained there. Resident bytes
rose from 9,285,632 to 31,850,496. The mapping owner is unknown. This is
evidence for balanced [NVML initialization](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlInitializationAndCleanup.html) and a
persistent cost within that process. It cannot rule out long-run leaks.
Failure injection covers failed initialization, enumeration, memory queries
and shutdown. Never unload another component's reference.

## First launch and warm latency

A standalone Release Windows snapshot after inactivity took 1649.56 ms in
the review build. Another first probe took 473.01 ms. Treat these as
cold-start observations with uncontrolled driver state. No reboot, cache
flush or GPU power changes were performed. The one-second target can be
missed. Run `profile_benchmark.exe windows` before the warm suite.

The final `benchmarks/profile.ps1 -BuildDir build/review/Release -Mode windows`
run reported first CLI 127.21 ms and first probe after the CLI suite 10.81 ms.
Excluding those first launches, 20 fresh processes per executable gave a
median 25.28 ms CLI lifetime and 11.05 ms snapshot, with snapshot p95
104.50 ms and maximum 108.28 ms. Median peak working set was 9.37 MiB.
Settled idle and persistent VRAM remain unmeasured.

## Empty CLI output

Replayed the original redirected .NET Process path against the starting
Release executable with independent stderr draining, stdout capture and
exit checks. There were zero empty or failed reports among 100 help, 100
passive and 100 live launches. Help bypasses discovery. The CMake regression
checks ten redirected reports per configuration through a second capture
path, including exit status and the report trailer. The benchmark now also
rejects missing trailers. The original zero-byte event remains unexplained.
The flush check detects write errors but does not prove a cause or fix.

As a follow-up control, a separate Release build from `2e33300` with the
explicit flush block removed was alternated with the original Release
executable for 100 live launches each. Both groups produced complete
reports through the same redirected pipes. Keep the regression and
investigate any recurrence with process exit and capture diagnostics.
