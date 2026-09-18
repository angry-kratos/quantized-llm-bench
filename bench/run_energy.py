"""Energy per generated token: decode-only run with GPU power sampling.

Runs llama-bench in pure decode mode (-p 0 -n 256) while sampling
nvidia-smi power.draw; joules/token = mean watts / decode tok/s.

Usage: python -m bench.run_energy [--set all] [--variants Q4_K_M,F16]
"""
import argparse
import json
import subprocess

from .common import load_config, model_path, pick_variants, runtime_bin, save_result
from .gpu_monitor import VramMonitor
from .thermal import cool_down, check_abort


def bench_variant(cfg, variant) -> dict | None:
    exe = runtime_bin(cfg, "llama-bench", "cuda")
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "-p", "0", "-n", "256", "-r", "3",
           "-ngl", "99", "-fa", "on", "-o", "json"]
    cool_down(variant["name"])
    with VramMonitor(0.1) as mon:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    check_abort()
    if r.returncode != 0:
        print(f"[{variant['name']}] FAILED")
        return None
    tg = next(round(run["avg_ts"], 2) for run in json.loads(r.stdout) if run["n_gen"] > 0)
    watts = mon.mean_power_w
    mj_per_tok = round(watts / tg * 1000, 1) if watts else None
    print(f"[{variant['name']}] {tg} tok/s @ {watts} W -> {mj_per_tok} mJ/token")
    return {"variant": variant["name"], "tg256_tok_s": tg,
            "mean_power_w": watts, "mj_per_token": mj_per_tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="vset", choices=["stock", "custom", "all"], default="all")
    ap.add_argument("--variants", help="comma-separated subset")
    args = ap.parse_args()
    cfg = load_config()
    wanted = set(args.variants.split(",")) if args.variants else None
    results = []
    for v in pick_variants(cfg, args.vset):
        if wanted and v["name"] not in wanted:
            continue
        row = bench_variant(cfg, v)
        if row:
            results.append(row)
    save_result(cfg, "energy", {"results": results})


if __name__ == "__main__":
    main()
