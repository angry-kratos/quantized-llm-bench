"""Runtime tuning sweep: squeeze the engine on the Pareto-candidate quants.

Sweeps llama.cpp runtime knobs that matter on a memory-constrained GPU:
  - flash attention on/off
  - KV cache precision (f16 vs q8_0)
  - micro-batch size (prefill tuning)
Reports pp/tg tokens/s + peak VRAM per configuration so the best
performance-per-MiB operating point can be chosen with data.

Usage: python -m bench.run_tuning [--variants Q4_K_M,Q5_K_M] [--backend cuda]
"""
import argparse
import itertools
import json
import subprocess

from .common import load_config, model_path, runtime_bin, save_result, gpu_available
from .gpu_monitor import VramMonitor
from .thermal import cool_down, check_abort

# knob -> llama-bench flag values
FA_OPTS = ["off", "on"]
KV_OPTS = ["f16", "q8_0", "q4_0"]      # -ctk/-ctv cache type
UBATCH_OPTS = [128, 256, 512, 1024]    # -ub micro-batch
NGL_OPTS = [0, 4, 8, 12, 16, 99]       # offload curve (16 layers in Llama-3.2-1B)


def bench_config(cfg, variant, backend, fa, kv, ub) -> dict | None:
    exe = runtime_bin(cfg, "llama-bench", backend)
    tp = cfg["throughput"]
    ngl = tp["n_gpu_layers"] if backend == "cuda" else 0
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "-p", "2048", "-n", "128", "-r", "2",
           "-ngl", str(ngl), "-fa", fa,
           "-ctk", kv, "-ctv", kv,
           "-ub", str(ub), "-o", "json"]
    cool_down(variant["name"])
    with VramMonitor(cfg["vram"]["poll_interval_s"]) as mon:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    check_abort()
    if r.returncode != 0:
        print(f"  config fa={fa} kv={kv} ub={ub} FAILED: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown'}")
        return None
    pp = tg = None
    for run in json.loads(r.stdout):
        if run["n_prompt"] > 0:
            pp = round(run["avg_ts"], 2)
        else:
            tg = round(run["avg_ts"], 2)
    row = {"flash_attn": fa, "kv_type": kv, "ubatch": ub,
           "pp2048_tok_s": pp, "tg128_tok_s": tg,
           "peak_vram_mib": mon.peak_mib if mon.available else None}
    print(f"  fa={fa:3} kv={kv:4} ub={ub:3} -> pp {pp} tok/s, tg {tg} tok/s, "
          f"peak {row['peak_vram_mib']} MiB")
    return row


def bench_offload(cfg, variant, backend, ngl) -> dict | None:
    """Offload curve: how throughput scales with layers on GPU."""
    exe = runtime_bin(cfg, "llama-bench", backend)
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "-p", "512", "-n", "128", "-r", "2",
           "-ngl", str(ngl), "-fa", "auto", "-o", "json"]
    cool_down(f"ngl={ngl}")
    with VramMonitor(cfg["vram"]["poll_interval_s"]) as mon:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    check_abort()
    if r.returncode != 0:
        print(f"  ngl={ngl} FAILED")
        return None
    pp = tg = None
    for run in json.loads(r.stdout):
        if run["n_prompt"] > 0:
            pp = round(run["avg_ts"], 2)
        else:
            tg = round(run["avg_ts"], 2)
    row = {"ngl": ngl, "pp512_tok_s": pp, "tg128_tok_s": tg,
           "peak_vram_mib": mon.peak_mib if mon.available else None}
    print(f"  ngl={ngl:3} -> pp {pp} tok/s, tg {tg} tok/s, peak {row['peak_vram_mib']} MiB")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu"],
                    default="cuda" if gpu_available() else "cpu")
    ap.add_argument("--variants", default="Q4_K_M,Q5_K_M,Q8_0",
                    help="Pareto candidates to tune (default: Q4_K_M,Q5_K_M,Q8_0)")
    ap.add_argument("--offload-variant", default="Q4_K_M",
                    help="variant for the -ngl offload curve")
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the result file")
    args = ap.parse_args()

    cfg = load_config()
    wanted = set(args.variants.split(","))
    results = []
    for v in cfg["variants"]:
        if v["name"] not in wanted:
            continue
        print(f"[{v['name']}] sweeping runtime configs")
        # fa=off measured once as a baseline; the full cross runs with fa=on
        combos = [("off", "f16", 512)] + [
            ("on", kv, ub) for kv, ub in itertools.product(KV_OPTS, UBATCH_OPTS)]
        rows = []
        for fa, kv, ub in combos:
            row = bench_config(cfg, v, args.backend, fa, kv, ub)
            if row:
                rows.append(row)
        best = max(rows, key=lambda r: r["tg128_tok_s"] or 0, default=None)
        results.append({"variant": v["name"], "configs": rows, "best_decode": best})

    offload = None
    if args.backend == "cuda" and not args.no_offload:
        ov = next((v for v in cfg["variants"] if v["name"] == args.offload_variant), None)
        if ov:
            print(f"[{ov['name']}] offload curve (-ngl sweep)")
            offload = [r for ngl in NGL_OPTS if (r := bench_offload(cfg, ov, args.backend, ngl))]

    name = f"tuning_{args.backend}" + (f"_{args.tag}" if args.tag else "")
    save_result(cfg, name,
                {"backend": args.backend, "results": results,
                 "offload_curve": {"variant": args.offload_variant, "points": offload}})


if __name__ == "__main__":
    main()
