"""Throughput benchmark: wraps llama-bench across all quant variants.

Measures prefill (pp) and decode (tg) tokens/s per variant, plus peak VRAM
while the benchmark runs. Emits results/throughput_<backend>.json.

Usage: python -m bench.run_throughput [--backend cuda|cpu] [--variants Q4_K_M,F16]
"""
import argparse
import json
import subprocess

from .common import load_config, model_path, pick_variants, runtime_bin, save_result, file_size_mb, gpu_available
from .gpu_monitor import VramMonitor
from .thermal import cool_down, check_abort


def bench_variant(cfg: dict, variant: dict, backend: str) -> dict:
    exe = runtime_bin(cfg, "llama-bench", backend)
    tp = cfg["throughput"]
    mp = model_path(cfg, variant)
    ngl = tp["n_gpu_layers"] if backend == "cuda" else 0
    cmd = [
        str(exe), "-m", str(mp),
        "-p", ",".join(str(x) for x in tp["prompt_sizes"]),
        "-n", ",".join(str(x) for x in tp["gen_sizes"]),
        "-r", str(tp["repetitions"]),
        "-ngl", str(ngl),
        "-fa", "on" if tp["flash_attn"] and backend == "cuda" else "auto",
        "-o", "json",
    ]
    print(f"[{variant['name']}] {' '.join(cmd)}")
    cool_down(variant["name"])
    with VramMonitor(cfg["vram"]["poll_interval_s"]) as mon:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    check_abort()
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise RuntimeError(f"llama-bench failed for {variant['name']}")
    runs = json.loads(r.stdout)
    tests = []
    for run in runs:
        kind = "pp" if run["n_prompt"] > 0 else "tg"
        n = run["n_prompt"] or run["n_gen"]
        tests.append({
            "test": f"{kind}{n}",
            "tokens_per_s_avg": round(run["avg_ts"], 2),
            "tokens_per_s_std": round(run["stddev_ts"], 2),
        })
    return {
        "variant": variant["name"],
        "bpw": variant["bpw"],
        "file_size_mb": file_size_mb(mp),
        "tests": tests,
        "peak_vram_mib": mon.peak_mib if mon.available else None,
        "baseline_vram_mib": mon.baseline_mib if mon.available else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu"],
                    default="cuda" if gpu_available() else "cpu")
    ap.add_argument("--variants", help="comma-separated subset, e.g. Q4_K_M,F16")
    ap.add_argument("--set", dest="vset", choices=["stock", "custom", "all"], default="stock")
    ap.add_argument("--tag", default="", help="suffix for the result file")
    args = ap.parse_args()

    cfg = load_config()
    wanted = set(args.variants.split(",")) if args.variants else None
    results = []
    for v in pick_variants(cfg, args.vset):
        if wanted and v["name"] not in wanted:
            continue
        results.append(bench_variant(cfg, v, args.backend))
    name = f"throughput_{args.backend}" + (f"_{args.tag}" if args.tag else "")
    save_result(cfg, name, {"backend": args.backend, "results": results})


if __name__ == "__main__":
    main()
