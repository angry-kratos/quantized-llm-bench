"""Background VRAM sampler built on nvidia-smi polling."""
import subprocess
import threading

from .common import nvidia_smi


class VramMonitor:
    """Samples total VRAM used (MiB) on a background thread; records the peak.

    Usage:
        with VramMonitor() as mon:
            ...work...
        mon.peak_mib, mon.baseline_mib
    """

    def __init__(self, interval_s: float = 0.15):
        self.interval_s = interval_s
        self.smi = nvidia_smi()
        self.samples: list[int] = []
        self.power_samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _query(self) -> tuple[int, float | None] | None:
        try:
            r = subprocess.run(
                [self.smi, "--query-gpu=memory.used,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            mem_s, pow_s = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            try:
                watts = float(pow_s)
            except ValueError:   # "[N/A]" on some laptop SKUs
                watts = None
            return int(mem_s), watts
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def _run(self):
        while not self._stop.wait(self.interval_s):
            v = self._query()
            if v is not None:
                self.samples.append(v[0])
                if v[1] is not None:
                    self.power_samples.append(v[1])

    def __enter__(self):
        if self.smi:
            v = self._query()
            self.baseline_mib = v[0] if v is not None else 0
            self._thread.start()
        else:
            self.baseline_mib = 0
        return self

    def __exit__(self, *a):
        if self.smi:
            self._stop.set()
            self._thread.join(timeout=5)

    @property
    def peak_mib(self) -> int:
        return max(self.samples, default=self.baseline_mib)

    @property
    def peak_delta_mib(self) -> int:
        return self.peak_mib - self.baseline_mib

    @property
    def mean_power_w(self) -> float | None:
        if not self.power_samples:
            return None
        return round(sum(self.power_samples) / len(self.power_samples), 1)

    @property
    def available(self) -> bool:
        return self.smi is not None
