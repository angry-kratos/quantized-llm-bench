"""Final showdown: out-of-the-box server config vs fully tuned config.

Same model, same hardware, same workload — only the runtime configuration
differs. This is the end-to-end proof that the tuning sweep translates into
user-visible serving wins.

Usage: python -m bench.run_showdown [--variant Q4_K_M] [--tuned-ub 512]
"""
import argparse
import subprocess

from .common import load_config, model_path, runtime_bin, save_result, gpu_available
from .gpu_monitor import VramMonitor
from .run_latency import PROMPTS, bench_level, one_request, wait_healthy
from .thermal import cool_down


def serve_and_measure(cfg, variant, label, extra_args) -> dict:
    lat = cfg["latency"]
    exe = runtime_bin(cfg, "llama-server", "cuda")
    cmd = [str(exe), "-m", str(model_path(cfg, variant)),
           "--port", str(lat["port"]), "-c", str(lat["ctx_size"]),
           "--no-webui"] + extra_args
    print(f"[{label}] {' '.join(cmd)}")
    cool_down(label)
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
    return {"label": label, "args": extra_args, "levels": levels,
            "serving_peak_vram_mib": mon.peak_mib if mon.available else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="Q4_K_M")
    ap.add_argument("--tuned-ub", type=int, default=512)
    ap.add_argument("--tuned-kv", default="q8_0")
    ap.add_argument("--tuned-np", type=int, default=4)
    args = ap.parse_args()
    if not gpu_available():
        raise SystemExit("showdown requires the GPU")

    cfg = load_config()
    v = next(x for x in cfg["variants"] if x["name"] == args.variant)

    default = serve_and_measure(cfg, v, "default", ["-ngl", "99"])
    tuned = serve_and_measure(cfg, v, "tuned", [
        "-ngl", "99", "-fa", "on",
        "-ctk", args.tuned_kv, "-ctv", args.tuned_kv,
        "-ub", str(args.tuned_ub),
        "-np", str(args.tuned_np),
    ])
    save_result(cfg, "showdown", {"variant": args.variant,
                                  "results": [default, tuned]})


if __name__ == "__main__":
    main()
