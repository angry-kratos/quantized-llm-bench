"""KL divergence vs the F16 reference — a stricter quality metric than PPL.

Perplexity only checks next-token likelihood of ground-truth text; KL
divergence compares the full output distribution of the quantized model
against F16 on every token, catching drift PPL can hide.

Two steps: (1) save F16 logits once; (2) score each variant against them.

Usage: python -m bench.run_kld [--set custom] [--variants XQ4-boost]
"""
import argparse
import re
import subprocess

from .common import ROOT, load_config, model_path, pick_variants, runtime_bin, save_result
from .run_perplexity import ensure_dataset
from .thermal import cool_down, check_abort

KLD_RE = re.compile(r"Mean\s+KLD:\s*([0-9.]+)")
SAME_TOP_RE = re.compile(r"Same top p:\s*([0-9.]+)")
CHUNKS = 16
CTX = 512


def logits_file(cfg):
    return cfg["results_dir"] / "raw" / "f16-logits.bin"


def ensure_logits(cfg, dataset):
    lf = logits_file(cfg)
    if lf.exists():
        return lf
    exe = runtime_bin(cfg, "llama-perplexity", "cuda")
    f16 = next(v for v in cfg["variants"] if v["name"] == "F16")
    cmd = [str(exe), "-m", str(model_path(cfg, f16)), "-f", str(dataset),
           "-c", str(CTX), "--chunks", str(CHUNKS), "-ngl", "99",
           "--kl-divergence-base", str(lf)]
    print("saving F16 reference logits ...")
    cool_down("F16-logits")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0 or not lf.exists():
        print((r.stdout + r.stderr)[-2000:])
        raise RuntimeError("failed to save F16 logits")
    return lf


def bench_variant(cfg, variant, lf) -> dict | None:
    exe = runtime_bin(cfg, "llama-perplexity", "cuda")
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "--kl-divergence-base", str(lf), "--kl-divergence",
           "-ngl", "99"]
    cool_down(variant["name"])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    check_abort()
    out = r.stdout + r.stderr
    m = KLD_RE.search(out)
    if not m:
        print(out[-2000:])
        return None
    st = SAME_TOP_RE.search(out)
    row = {"variant": variant["name"], "mean_kld": float(m.group(1)),
           "same_top_pct": float(st.group(1)) if st else None}
    print(f"[{variant['name']}] mean KLD {row['mean_kld']}, same-top {row['same_top_pct']}%")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="vset", choices=["stock", "custom", "all"], default="all")
    ap.add_argument("--variants", help="comma-separated subset")
    args = ap.parse_args()
    cfg = load_config()
    dataset = ensure_dataset(cfg)
    lf = ensure_logits(cfg, dataset)
    wanted = set(args.variants.split(",")) if args.variants else None
    results = []
    for v in pick_variants(cfg, args.vset):
        if v["name"] == "F16" or (wanted and v["name"] not in wanted):
            continue
        row = bench_variant(cfg, v, lf)
        if row:
            results.append(row)
    save_result(cfg, "kld", {"results": results})


if __name__ == "__main__":
    main()
