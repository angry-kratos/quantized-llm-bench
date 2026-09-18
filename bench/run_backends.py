"""Backend comparison: CUDA vs Vulkan vs CPU on identical hardware and model.

Usage: python -m bench.run_backends [--variant Q4_K_M]
"""
import argparse
import json
import subprocess

from .common import load_config, model_path, save_result
from .gpu_monitor import VramMonitor
from .thermal import cool_down, check_abort

BACKENDS = ["cuda", "vulkan", "cpu"]


def bench_backend(cfg, variant, backend) -> dict | None:
    exe = cfg["runtime_dir"] / backend / "llama-bench.exe"
    if not exe.exists():
        print(f"[{backend}] runtime not installed, skipping")
        return None
    ngl = 0 if backend == "cpu" else 99
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "-p", "512", "-n", "128", "-r", "3",
           "-ngl", str(ngl), "-o", "json"]
    print(f"[{backend}] running ...")
    cool_down(backend)
    with VramMonitor(cfg["vram"]["poll_interval_s"]) as mon:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    check_abort()
    if r.returncode != 0:
        print(r.stderr[-1000:])
        return None
    pp = tg = None
    for run in json.loads(r.stdout):
        if run["n_prompt"] > 0:
            pp = round(run["avg_ts"], 2)
        else:
            tg = round(run["avg_ts"], 2)
    print(f"[{backend}] pp512 {pp} tok/s, tg128 {tg} tok/s")
    return {"backend": backend, "pp512_tok_s": pp, "tg128_tok_s": tg,
            "peak_vram_mib": mon.peak_mib if mon.available else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="Q4_K_M")
    args = ap.parse_args()
    cfg = load_config()
    v = next(x for x in cfg["variants"] if x["name"] == args.variant)
    rows = [r for b in BACKENDS if (r := bench_backend(cfg, v, b))]
    save_result(cfg, "backends", {"variant": args.variant, "results": rows})


if __name__ == "__main__":
    main()
