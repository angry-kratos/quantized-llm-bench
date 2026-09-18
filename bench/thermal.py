"""Thermal guard: paces benchmark runs so a thin laptop never overheats.

Sustained back-to-back GPU benchmarking can thermal-trip a laptop (hard
shutdown). Every heavy run calls cool_down() first: it blocks until the GPU
is at or below START_MAX_C, and records temperatures so results can be
audited for throttling.
"""
import subprocess
import time

from .common import nvidia_smi

START_MAX_C = 62    # do not start a run above this
ABORT_C = 87        # abort the suite if we ever see this mid-run
POLL_S = 5
MAX_WAIT_S = 600


def gpu_temp() -> int | None:
    smi = nvidia_smi()
    if not smi:
        return None
    try:
        r = subprocess.run([smi, "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return int(r.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def cool_down(label: str = "") -> int | None:
    """Block until GPU <= START_MAX_C. Returns the temperature at start."""
    t = gpu_temp()
    if t is None:
        return None
    waited = 0
    while t > START_MAX_C and waited < MAX_WAIT_S:
        print(f"  [thermal] {label} GPU at {t}C, waiting to cool to {START_MAX_C}C ...")
        time.sleep(POLL_S)
        waited += POLL_S
        t = gpu_temp()
    return t


def check_abort():
    t = gpu_temp()
    if t is not None and t >= ABORT_C:
        raise SystemExit(f"[thermal] GPU at {t}C >= {ABORT_C}C — aborting to protect hardware")
