"""Shared plumbing: config loading, runtime resolution, result IO."""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("model_dir", "runtime_dir", "results_dir", "report_dir"):
        cfg[key] = ROOT / cfg[key]
    return cfg


def nvidia_smi() -> str | None:
    """Return path to a working nvidia-smi, or None if no NVIDIA GPU is usable."""
    for cand in (
        shutil.which("nvidia-smi"),
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ):
        if cand and Path(cand).exists():
            try:
                r = subprocess.run([cand, "--query-gpu=name", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=10)
                if r.returncode == 0 and r.stdout.strip():
                    return cand
            except (OSError, subprocess.TimeoutExpired):
                pass
    return None


def gpu_available() -> bool:
    return nvidia_smi() is not None


def runtime_bin(cfg: dict, tool: str, backend: str | None = None) -> Path:
    """Resolve a llama.cpp tool (llama-bench, llama-server, llama-perplexity).

    backend: 'cuda' | 'cpu' | None (auto: cuda if a GPU is visible).
    """
    if backend is None:
        backend = "cuda" if gpu_available() else "cpu"
    exe = cfg["runtime_dir"] / backend / f"{tool}.exe"
    if not exe.exists():
        sys.exit(f"error: {exe} not found — run scripts/download_runtime.ps1 first")
    return exe


def pick_variants(cfg: dict, which: str) -> list[dict]:
    """which: 'stock' | 'custom' | 'all'."""
    stock = cfg["variants"]
    custom = cfg.get("custom_variants", [])
    return {"stock": stock, "custom": custom, "all": stock + custom}[which]


def model_path(cfg: dict, variant: dict) -> Path:
    p = cfg["model_dir"] / variant["file"]
    if not p.exists():
        sys.exit(f"error: model {p} missing — run scripts/download_models.ps1 first")
    return p


def save_result(cfg: dict, name: str, payload: dict) -> Path:
    payload["_meta"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": os.environ.get("COMPUTERNAME", "unknown"),
    }
    out = cfg["results_dir"] / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"saved -> {out}")
    return out


def file_size_mb(p: Path) -> float:
    return round(p.stat().st_size / (1024 * 1024), 1)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0
