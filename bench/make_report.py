"""Aggregate results/*.json into report/RESULTS.md plus matplotlib figures.

Usage: python -m bench.make_report [--backend cuda|cpu]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import load_config, gpu_available

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})


def load(cfg, name):
    p = cfg["results_dir"] / f"{name}.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def get_test(r, test):
    for t in r["tests"]:
        if t["test"] == test:
            return t["tokens_per_s_avg"]
    return None


def fig_throughput(cfg, thr, backend):
    names = [r["variant"] for r in thr["results"]]
    tg = [get_test(r, "tg128") for r in thr["results"]]
    pp = [get_test(r, "pp512") for r in thr["results"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, tg, color="#4C72B0")
    axes[0].set_title(f"Decode throughput (tg128), {backend}")
    axes[0].set_ylabel("tokens/s")
    axes[1].bar(names, pp, color="#DD8452")
    axes[1].set_title(f"Prefill throughput (pp512), {backend}")
    axes[1].set_ylabel("tokens/s")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    out = cfg["report_dir"] / "figures" / f"throughput_{backend}.png"
    fig.savefig(out); plt.close(fig)
    return out


def fig_vram(cfg, thr, lat, backend):
    names = [r["variant"] for r in thr["results"]]
    sizes = [r["file_size_mb"] for r in thr["results"]]
    peaks = [r.get("peak_vram_mib") for r in thr["results"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], sizes, width=0.4, label="model file (MB)", color="#55A868")
    if all(p is not None for p in peaks):
        ax.bar([i + 0.2 for i in x], peaks, width=0.4, label="peak VRAM (MiB)", color="#C44E52")
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=45)
    ax.set_title(f"Memory footprint per variant, {backend}")
    ax.legend()
    fig.tight_layout()
    out = cfg["report_dir"] / "figures" / f"memory_{backend}.png"
    fig.savefig(out); plt.close(fig)
    return out


def fig_quality(cfg, ppl, thr, backend):
    size = {r["variant"]: r["file_size_mb"] for r in thr["results"]}
    pts = [(size.get(r["variant"]), r["ppl"], r["variant"]) for r in ppl["results"]
           if size.get(r["variant"])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=60, color="#4C72B0")
    for sx, sy, name in pts:
        ax.annotate(name, (sx, sy), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("model file size (MB)")
    ax.set_ylabel("wikitext-2 perplexity (lower = better)")
    ax.set_title("Quality vs size Pareto")
    fig.tight_layout()
    out = cfg["report_dir"] / "figures" / "quality_pareto.png"
    fig.savefig(out); plt.close(fig)
    return out


def fig_latency(cfg, lat, backend):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r in lat["results"]:
        cs = [l["concurrency"] for l in r["levels"]]
        axes[0].plot(cs, [l["ttft_ms"]["p95"] for l in r["levels"]], marker="o", label=r["variant"])
        axes[1].plot(cs, [l["aggregate_tokens_per_s"] for l in r["levels"]], marker="o", label=r["variant"])
    axes[0].set_title("TTFT p95 vs concurrency"); axes[0].set_ylabel("ms"); axes[0].set_xlabel("concurrency")
    axes[1].set_title("Aggregate throughput vs concurrency"); axes[1].set_ylabel("tokens/s"); axes[1].set_xlabel("concurrency")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out = cfg["report_dir"] / "figures" / f"latency_{backend}.png"
    fig.savefig(out); plt.close(fig)
    return out


def fig_offload(cfg, tun):
    oc = tun.get("offload_curve")
    if not oc or not oc.get("points"):
        return
    pts = oc["points"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([p["ngl"] for p in pts], [p["tg128_tok_s"] for p in pts],
            marker="o", color="#4C72B0", label="decode tok/s")
    ax2 = ax.twinx()
    ax2.plot([p["ngl"] for p in pts], [p["peak_vram_mib"] for p in pts],
             marker="s", color="#C44E52", label="peak VRAM MiB")
    ax2.grid(False)
    ax.set_xlabel("layers offloaded to GPU (-ngl)")
    ax.set_ylabel("decode tok/s", color="#4C72B0")
    ax2.set_ylabel("peak VRAM (MiB)", color="#C44E52")
    ax.set_title(f"GPU offload curve ({oc['variant']})")
    fig.tight_layout()
    fig.savefig(cfg["report_dir"] / "figures" / "offload_curve.png"); plt.close(fig)


def fig_backends(cfg, bk):
    rows = bk["results"]
    names = [r["backend"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].bar(names, [r["pp512_tok_s"] for r in rows], color="#DD8452")
    axes[0].set_title(f"Prefill pp512 ({bk['variant']})"); axes[0].set_ylabel("tokens/s")
    axes[1].bar(names, [r["tg128_tok_s"] for r in rows], color="#4C72B0")
    axes[1].set_title(f"Decode tg128 ({bk['variant']})"); axes[1].set_ylabel("tokens/s")
    fig.tight_layout()
    fig.savefig(cfg["report_dir"] / "figures" / "backends.png"); plt.close(fig)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu"],
                    default="cuda" if gpu_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config()
    b = args.backend
    thr, lat, ppl = load(cfg, f"throughput_{b}"), load(cfg, f"latency_{b}"), load(cfg, f"perplexity_{b}")

    (cfg["report_dir"] / "figures").mkdir(parents=True, exist_ok=True)
    md = [f"# Results — {cfg['model_family']} ({b} backend)\n"]

    if thr:
        fig_throughput(cfg, thr, b)
        fig_vram(cfg, thr, lat, b)
        rows = [[r["variant"], r["bpw"], r["file_size_mb"],
                 get_test(r, "pp512"), get_test(r, "pp2048"), get_test(r, "tg128"),
                 r.get("peak_vram_mib") or "n/a"] for r in thr["results"]]
        md += ["## Throughput & memory\n",
               md_table(["variant", "bpw", "size (MB)", "pp512 tok/s", "pp2048 tok/s",
                         "tg128 tok/s", "peak VRAM (MiB)"], rows),
               f"\n![throughput](figures/throughput_{b}.png)\n",
               f"![memory](figures/memory_{b}.png)\n"]

    if lat:
        fig_latency(cfg, lat, b)
        rows = []
        for r in lat["results"]:
            for l in r["levels"]:
                rows.append([r["variant"], l["concurrency"],
                             l["ttft_ms"]["p50"], l["ttft_ms"]["p95"],
                             l["itl_ms"]["p50"], l["itl_ms"]["p95"],
                             l["e2e_s"]["p50"], l["aggregate_tokens_per_s"],
                             r.get("serving_peak_vram_mib") or "n/a"])
        md += ["## Serving latency (streaming, llama-server)\n",
               md_table(["variant", "conc", "TTFT p50 (ms)", "TTFT p95 (ms)",
                         "ITL p50 (ms)", "ITL p95 (ms)", "e2e p50 (s)",
                         "agg tok/s", "serve VRAM (MiB)"], rows),
               f"\n![latency](figures/latency_{b}.png)\n"]

    if ppl:
        if thr:
            fig_quality(cfg, ppl, thr, b)
            md.append("## Quality (wikitext-2 perplexity)\n")
        base = next((r["ppl"] for r in ppl["results"] if r["variant"] == "F16"), None)
        rows = [[r["variant"], r["ppl"], r["ppl_err"],
                 f"+{round((r['ppl'] / base - 1) * 100, 2)}%" if base else "n/a"]
                for r in ppl["results"]]
        md += [md_table(["variant", "PPL", "±err", "vs F16"], rows),
               "\n![quality](figures/quality_pareto.png)\n"]

    tun = load(cfg, f"tuning_{b}")
    if tun:
        md.append("## Runtime tuning sweep\n")
        for r in tun["results"]:
            rows = [[c["flash_attn"], c["kv_type"], c["ubatch"],
                     c["pp2048_tok_s"], c["tg128_tok_s"], c["peak_vram_mib"] or "n/a"]
                    for c in r["configs"]]
            md += [f"### {r['variant']}\n",
                   md_table(["flash_attn", "kv type", "ubatch", "pp2048 tok/s",
                             "tg128 tok/s", "peak VRAM (MiB)"], rows), ""]
        fig_offload(cfg, tun)
        if tun.get("offload_curve", {}).get("points"):
            rows = [[p["ngl"], p["pp512_tok_s"], p["tg128_tok_s"], p["peak_vram_mib"] or "n/a"]
                    for p in tun["offload_curve"]["points"]]
            md += [f"### GPU offload curve ({tun['offload_curve']['variant']})\n",
                   md_table(["-ngl", "pp512 tok/s", "tg128 tok/s", "peak VRAM (MiB)"], rows),
                   "\n![offload](figures/offload_curve.png)\n"]

    bk = load(cfg, "backends")
    if bk:
        fig_backends(cfg, bk)
        rows = [[r["backend"], r["pp512_tok_s"], r["tg128_tok_s"], r["peak_vram_mib"] or "n/a"]
                for r in bk["results"]]
        md += [f"## Backend comparison ({bk['variant']})\n",
               md_table(["backend", "pp512 tok/s", "tg128 tok/s", "peak VRAM (MiB)"], rows),
               "\n![backends](figures/backends.png)\n"]

    sd = load(cfg, "showdown")
    if sd:
        rows = []
        for r in sd["results"]:
            for l in r["levels"]:
                rows.append([r["label"], l["concurrency"],
                             l["ttft_ms"]["p50"], l["ttft_ms"]["p95"],
                             l["itl_ms"]["p50"], l["e2e_s"]["p50"],
                             l["aggregate_tokens_per_s"],
                             r.get("serving_peak_vram_mib") or "n/a"])
        md += [f"## Showdown: default vs tuned serving ({sd['variant']})\n",
               md_table(["config", "conc", "TTFT p50 (ms)", "TTFT p95 (ms)",
                         "ITL p50 (ms)", "e2e p50 (s)", "agg tok/s",
                         "serve VRAM (MiB)"], rows), ""]

    cthr, cppl = load(cfg, f"throughput_{b}_custom"), load(cfg, f"perplexity_{b}_custom")
    if cthr and cppl:
        ppl_by = {r["variant"]: r["ppl"] for r in cppl["results"]}
        recipes = {v["name"]: v.get("recipe", "") for v in cfg.get("custom_variants", [])}
        rows = [[r["variant"], recipes.get(r["variant"], ""), r["file_size_mb"],
                 get_test(r, "tg128"), r.get("peak_vram_mib") or "n/a",
                 ppl_by.get(r["variant"], "n/a")] for r in cthr["results"]]
        md += ["## Custom quantizations (imatrix-calibrated, mixed precision)\n",
               md_table(["variant", "recipe", "size (MB)", "tg128 tok/s",
                         "peak VRAM (MiB)", "PPL"], rows), ""]

    kld = load(cfg, "kld")
    if kld:
        rows = [[r["variant"], r["mean_kld"], r["same_top_pct"]] for r in kld["results"]]
        md += ["## KL divergence vs F16 (stricter than PPL)\n",
               md_table(["variant", "mean KLD", "same top token %"], rows), ""]

    en = load(cfg, "energy")
    if en:
        rows = [[r["variant"], r["tg256_tok_s"], r["mean_power_w"] or "n/a",
                 r["mj_per_token"] or "n/a"] for r in en["results"]]
        md += ["## Energy per generated token (decode-only, power sampled)\n",
               md_table(["variant", "tg256 tok/s", "mean W", "mJ/token"], rows), ""]

    out = cfg["report_dir"] / "RESULTS.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
