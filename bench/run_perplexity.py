"""Quality benchmark: wikitext-2 perplexity per quant variant.

Quantization saves memory but costs model quality; perplexity quantifies that
cost so the throughput/VRAM wins can be judged against accuracy loss.

Usage: python -m bench.run_perplexity [--backend cuda|cpu] [--variants Q4_K_M]
"""
import argparse
import io
import re
import subprocess
import zipfile

import requests

from .common import ROOT, load_config, model_path, pick_variants, runtime_bin, save_result, gpu_available
from .thermal import cool_down, check_abort

PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def ensure_dataset(cfg: dict):
    ppl = cfg["perplexity"]
    target = ROOT / "results" / "raw" / ppl["dataset_file"]
    if target.exists():
        return target
    print("downloading wikitext-2-raw ...")
    r = requests.get(ppl["dataset_url"], timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(ROOT / "results" / "raw")
    if not target.exists():
        raise FileNotFoundError(f"{target} not in archive")
    return target


def bench_variant(cfg: dict, variant: dict, backend: str, dataset) -> dict:
    ppl = cfg["perplexity"]
    exe = runtime_bin(cfg, "llama-perplexity", backend)
    ngl = 99 if backend == "cuda" else 0
    cmd = [str(exe), "-m", str(model_path(cfg, variant)), "-f", str(dataset),
           "-c", str(ppl["ctx_size"]), "--chunks", str(ppl["chunks"]), "-ngl", str(ngl)]
    start_temp = cool_down(variant["name"])
    print(f"[{variant['name']}] (GPU {start_temp}C) {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    check_abort()
    out = r.stdout + r.stderr
    m = PPL_RE.search(out)
    if not m:
        print(out[-3000:])
        raise RuntimeError(f"could not parse PPL for {variant['name']}")
    return {"variant": variant["name"], "bpw": variant["bpw"],
            "ppl": float(m.group(1)), "ppl_err": float(m.group(2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu"],
                    default="cuda" if gpu_available() else "cpu")
    ap.add_argument("--variants", help="comma-separated subset")
    ap.add_argument("--set", dest="vset", choices=["stock", "custom", "all"], default="stock")
    ap.add_argument("--tag", default="", help="suffix for the result file")
    args = ap.parse_args()

    cfg = load_config()
    dataset = ensure_dataset(cfg)
    wanted = set(args.variants.split(",")) if args.variants else None
    results = []
    for v in pick_variants(cfg, args.vset):
        if wanted and v["name"] not in wanted:
            continue
        results.append(bench_variant(cfg, v, args.backend, dataset))
    name = f"perplexity_{args.backend}" + (f"_{args.tag}" if args.tag else "")
    save_result(cfg, name, {"backend": args.backend, "results": results})


if __name__ == "__main__":
    main()
