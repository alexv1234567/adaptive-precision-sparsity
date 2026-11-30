"""Latency, memory and energy measurement (Section IV-E).

Latency: CUDA events, 50 warm-up iterations, then the median of 200 timed iterations.
Energy:  GPU power sampled every 100 ms with nvidia-smi while the workload runs
         continuously; energy per inference = mean power x time per batch / batch size.
"""
import shutil
import statistics
import subprocess
import threading
import time

import torch

from . import config as C
from .utils import free_memory


def time_fn(fn, device, warmup=C.WARMUP_ITERS, iters=C.TIMED_ITERS):
    """Time a zero-argument callable. Returns median/mean/p10/p90 in milliseconds."""
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for s, e in zip(starts, ends):
                s.record()
                fn()
                e.record()
            torch.cuda.synchronize()
            times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        else:
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn()
                times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "p10_ms": times[int(0.1 * (len(times) - 1))],
        "p90_ms": times[int(0.9 * (len(times) - 1))],
    }


def forward_fn(model, inputs, autocast=False):
    def fn():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast):
            return model(**inputs)
    return fn


def model_memory(model, inputs, device, autocast=False):
    """Allocated GPU memory with the model loaded, and the peak during one forward pass.
    Measures the whole model (embeddings, activations, workspace), unlike Table II."""
    if device.type != "cuda":
        return {"allocated_mb": None, "peak_inference_mb": None}
    free_memory()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    with torch.inference_mode():
        forward_fn(model, inputs, autocast)()
    torch.cuda.synchronize()
    return {"allocated_mb": allocated / 1e6,
            "peak_inference_mb": torch.cuda.max_memory_allocated() / 1e6}


# ----------------------------------------------------------------------------- power
_POWER_FIELD = "unset"


def _power_field():
    """Pick an nvidia-smi power field that returns a number on this machine."""
    global _POWER_FIELD
    if _POWER_FIELD != "unset":
        return _POWER_FIELD
    _POWER_FIELD = None
    if shutil.which("nvidia-smi") is None:
        return None
    for field in ("power.draw.instant", "power.draw"):
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits",
                                  "-i", "0"], capture_output=True, text=True, timeout=10).stdout
            float(out.strip().splitlines()[0])
            _POWER_FIELD = field
            break
        except Exception:
            continue
    return _POWER_FIELD


class PowerSampler:
    """Runs `nvidia-smi -lms 100` in the background and collects (timestamp, watts)."""

    def __init__(self, interval_ms=C.POWER_INTERVAL_MS, gpu_index=0):
        self.interval_ms = interval_ms
        self.gpu_index = gpu_index
        self.samples = []
        self.proc = None

    def __enter__(self):
        field = _power_field()
        if field is None:
            return self
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits",
             "-lms", str(self.interval_ms), "-i", str(self.gpu_index)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        time.sleep(1.0)   # let nvidia-smi start before the workload begins
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.time(), float(line.strip())))
            except ValueError:
                pass

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.thread.join(timeout=5)

    def mean_watts(self, t0, t1):
        vals = [w for t, w in self.samples if t0 <= t <= t1]
        return statistics.fmean(vals) if len(vals) >= 3 else None


def measure_energy(fn, device, batch_size, seconds=5.0):
    """Run `fn` back to back for `seconds` while sampling power."""
    if device.type != "cuda":
        return {"available": False, "reason": "not on a CUDA device"}
    with torch.inference_mode():
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        with PowerSampler() as ps:
            if ps.proc is None:
                return {"available": False, "reason": "nvidia-smi power reading not available"}
            t0 = time.time()
            iters = 0
            while time.time() - t0 < seconds:
                fn()
                iters += 1
                if iters % 10 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            t1 = time.time()
    watts = ps.mean_watts(t0, t1)
    if watts is None:
        return {"available": False, "reason": "too few power samples"}
    s_per_batch = (t1 - t0) / iters
    return {
        "available": True,
        "mean_power_w": watts,
        "n_samples": sum(1 for t, _ in ps.samples if t0 <= t <= t1),
        "joules_per_inference": watts * s_per_batch / batch_size,
    }
