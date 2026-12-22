"""025. Stop only the disposable probe we launch and observe its worker exit."""
import ctypes
import time
import readiness as r


def check(folder):
    folder.mkdir()
    if r.b.sha(r.v.MODELS["cpu"]) != r.c.STORIES:
        raise ValueError("Unexpected fixture")
    args, env = r.command("idle", "resident", None)
    r.v.screen(2048)
    log = folder/"parent.log"
    with r.b.server(args, r.CLI.parent, log, dict(r.b.environment(), **env)) as parent:
        monitor = r.b.Monitor(parent)
        deadline = time.monotonic()+30
        while b"REQUEST id=2 " not in log.read_bytes():
            if parent.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Worker did not reach the loaded idle window")
            time.sleep(.05)
        worker, = [pid for pid, (pid_parent, name) in monitor.processes().items()
                   if pid_parent == parent.pid and name.lower() == "calibration_probe.exe"]
        handle = monitor.open(0x100000, False, worker)  # SYNCHRONIZE only
        if not handle:
            raise OSError("Cannot observe the worker")
        try:
            wait = ctypes.WinDLL("kernel32.dll", winmode=0x800).WaitForSingleObject
            wait.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            if wait(handle, 0) != 258:
                raise RuntimeError("Worker already gone")
            parent.terminate()
            parent.wait(timeout=5)
            if wait(handle, 3000) != 0:
                raise RuntimeError("Worker survived abrupt parent exit")
            print("Observed worker exit within 3 seconds of terminating its probe parent")
        finally:
            monitor.close(handle)
    args, _ = r.command("cpu", "cpu8", None)
    r.v.screen(2048)
    with r.b.server(args, r.CLI.parent, folder/"next.log", r.b.environment()) as proc:
        if proc.wait(timeout=30) or b"input=24 output=32" not in (folder/"next.log").read_bytes():
            raise RuntimeError("Subsequent CPU delivery failed")
    print("Fresh CPU delivery passed")


if __name__ == "__main__":
    (r.b.ROOT/"build/m6a").mkdir(exist_ok=True)
    r.v.locked(lambda: check(r.ROOT/f"termination-{time.time_ns()}"))
