"""Serving latency benchmark against llama-server.

Per variant: boots llama-server, drives streaming chat completions at several
concurrency levels, and reports TTFT / inter-token latency / end-to-end
percentiles plus aggregate throughput and serving VRAM footprint.

Usage: python -m bench.run_latency [--backend cuda|cpu] [--variants Q4_K_M]
"""
import argparse
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from .common import load_config, model_path, runtime_bin, save_result, gpu_available
from .gpu_monitor import VramMonitor
from .thermal import cool_down

PROMPTS = [
    "Explain how a hash map works to a new programmer.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Summarize the causes of the French Revolution.",
    "Describe the difference between TCP and UDP.",
    "Give three tips for improving sleep quality and explain why each works.",
    "Explain what quantization means in the context of neural networks.",
    "Write a product description for a mechanical keyboard.",
    "What are the trade-offs between SQL and NoSQL databases?",
    "Explain photosynthesis at a high-school level.",
    "Draft a polite email declining a meeting invitation.",
    "Describe how garbage collection works in modern runtimes.",
    "Explain the bias-variance trade-off in machine learning.",
    "Write a haiku sequence about the four seasons, with commentary.",
    "Compare electric cars and hybrids for a first-time buyer.",
    "Explain what a CDN is and why websites use one.",
    "Describe the plot of a heist movie set in a library.",
]


def wait_healthy(port: int, timeout_s: int = 120):
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become healthy")


def one_request(port: int, prompt: str, max_tokens: int) -> dict:
    """Streamed chat completion; returns ttft, itl list, e2e, token count."""
    t0 = time.perf_counter()
    ttft = None
    stamps = []
    with requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "stream": True, "temperature": 0.0},
        stream=True, timeout=300,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("content"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                stamps.append(now)
    e2e = time.perf_counter() - t0
    itl = [b - a for a, b in zip(stamps, stamps[1:])]
    return {"ttft_s": ttft, "e2e_s": e2e, "n_tokens": len(stamps), "itl_s": itl}


def pct(vals, q):
    return round(float(np.percentile(vals, q)), 4) if vals else None


def bench_level(port: int, concurrency: int, n_requests: int, max_tokens: int) -> dict:
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n_requests)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(lambda p: one_request(port, p, max_tokens), prompts))
    wall = time.perf_counter() - t0
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    itls = [x for r in results for x in r["itl_s"]]
    e2es = [r["e2e_s"] for r in results]
    total_tokens = sum(r["n_tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "n_requests": n_requests,
        "ttft_ms": {"p50": pct(ttfts, 50) and round(pct(ttfts, 50) * 1000, 1),
                    "p95": pct(ttfts, 95) and round(pct(ttfts, 95) * 1000, 1),
                    "p99": pct(ttfts, 99) and round(pct(ttfts, 99) * 1000, 1)},
        "itl_ms": {"p50": pct(itls, 50) and round(pct(itls, 50) * 1000, 2),
                   "p95": pct(itls, 95) and round(pct(itls, 95) * 1000, 2),
                   "p99": pct(itls, 99) and round(pct(itls, 99) * 1000, 2)},
        "e2e_s": {"p50": pct(e2es, 50), "p95": pct(e2es, 95)},
        "aggregate_tokens_per_s": round(total_tokens / wall, 2),
        "mean_tokens_per_request": round(statistics.mean(r["n_tokens"] for r in results), 1),
    }


def bench_variant(cfg: dict, variant: dict, backend: str) -> dict:
    lat = cfg["latency"]
    exe = runtime_bin(cfg, "llama-server", backend)
    ngl = lat["n_gpu_layers"] if backend == "cuda" else 0
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "--port", str(lat["port"]), "-c", str(lat["ctx_size"]),
           "-ngl", str(ngl), "--no-webui"]
    print(f"[{variant['name']}] starting server: {' '.join(cmd)}")
    cool_down(variant["name"])
    with VramMonitor(cfg["vram"]["poll_interval_s"]) as mon:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_healthy(lat["port"])
            for _ in range(lat["warmup_requests"]):
                one_request(lat["port"], PROMPTS[0], 32)
            levels = [bench_level(lat["port"], c, lat["requests_per_level"], lat["max_tokens"])
                      for c in lat["concurrency_levels"]]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
    return {
        "variant": variant["name"],
        "levels": levels,
        "serving_peak_vram_mib": mon.peak_mib if mon.available else None,
        "baseline_vram_mib": mon.baseline_mib if mon.available else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cuda", "cpu"],
                    default="cuda" if gpu_available() else "cpu")
    ap.add_argument("--variants", help="comma-separated subset")
    args = ap.parse_args()

    cfg = load_config()
    wanted = set(args.variants.split(",")) if args.variants else None
    results = []
    for v in cfg["variants"]:
        if wanted and v["name"] not in wanted:
            continue
        results.append(bench_variant(cfg, v, args.backend))
    save_result(cfg, f"latency_{args.backend}", {"backend": args.backend, "results": results})


if __name__ == "__main__":
    main()
