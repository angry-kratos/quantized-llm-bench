# Quantized LLM Inference on a 6 GB Laptop GPU

A local inference stack and repeatable benchmarking workflow for 1B-class LLMs
on a memory-constrained consumer GPU (NVIDIA RTX 4050 Laptop, 6 GB VRAM),
comparing full-precision and quantized variants on **throughput**, **latency**,
**VRAM footprint**, and **quality** (perplexity).

Model under test: **Llama-3.2-1B-Instruct** across 8 precision levels, from
F16 (16 bit) down to IQ3_M (~3.7 bits/weight), served with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (CUDA backend).

## Why

Consumer laptops can run small LLMs locally, but VRAM is the binding
constraint: a 1B model at F16 already takes ~2.4 GB before the KV cache and
CUDA overheads. Quantization trades a small amount of model quality for large
memory and bandwidth savings — but the trade-off is empirical, not obvious.
This project measures it end to end on real hardware.

## What is measured

| Axis | Tool | Metrics |
|---|---|---|
| Offline throughput | `llama-bench` | prefill tok/s (pp512, pp2048), decode tok/s (tg128), 3 reps ± stddev |
| Serving latency | `llama-server` + custom async client | TTFT p50/p95/p99, inter-token latency p50/p95/p99, e2e, aggregate tok/s at concurrency 1/4/8 |
| Memory | `nvidia-smi` background sampler | peak VRAM during bench and during serving (model + KV cache + CUDA ctx) |
| Quality | `llama-perplexity` | wikitext-2 perplexity, degradation vs F16 baseline |

## Layout

```
config.yaml            # single source of truth: variants, bench parameters
bench/
  run_throughput.py    # llama-bench wrapper -> results/throughput_<backend>.json
  run_latency.py       # streaming serving benchmark -> results/latency_<backend>.json
  run_perplexity.py    # wikitext-2 PPL -> results/perplexity_<backend>.json
  make_report.py       # aggregates results -> report/RESULTS.md + figures
  gpu_monitor.py       # nvidia-smi polling thread (peak VRAM)
  common.py            # config/runtime/model resolution
scripts/
  download_runtime.ps1 # fetch llama.cpp prebuilt CUDA + CPU binaries
  download_models.ps1  # fetch all GGUF variants from Hugging Face
  run_all.ps1          # full suite, one command
```

## Reproduce

```powershell
pip install -r requirements.txt
.\scripts\download_runtime.ps1     # llama.cpp b11026, CUDA 12.4 + CPU builds
.\scripts\download_models.ps1      # 8 GGUF variants (~8 GB)
.\scripts\run_all.ps1 -Backend cuda
# -> report\RESULTS.md, report\figures\*.png
```

Every benchmark is config-driven (`config.yaml`), emits raw JSON with
timestamps into `results/`, and the report is regenerated from raw data — no
hand-edited numbers.

## Design notes

- **Full GPU offload** (`-ngl 99`): a 1B model fits entirely in 6 GB at every
  precision tested, so results isolate quantization effects rather than
  layer-offload effects.
- **Prefill vs decode split**: prefill is compute-bound, decode is
  memory-bandwidth-bound; quantization mainly accelerates decode by shrinking
  the bytes-per-weight that must be streamed each token.
- **Streaming latency client**: measures what a user actually feels — time to
  first token and inter-token cadence — not just offline tok/s.
- **Quality guardrail**: perplexity on wikitext-2 against the F16 baseline
  keeps the speed/memory wins honest.

## Headline results (RTX 4050 Laptop, 6 GB)

- **Q4_K_M decodes 2.8× faster than F16** (186 vs 67 tok/s) at **45% less
  peak VRAM** (1.9 vs 3.6 GB) for **+4% perplexity**; Q5_K_M is +0.2% PPL at
  2.4× — quantization is effectively free on this hardware until ~4 bit.
- **Flash attention doubles prefill** (5.8k → 11.9k tok/s); micro-batch 512
  is the saturation point; KV-cache quantization only pays at long context.
- **Tuned serving config (`-fa on -ub 512 -np 4`) cuts TTFT p95 at
  concurrency 4 from 338 ms → 33 ms (−90%) and lifts aggregate throughput
  23%** over the out-of-the-box server — same model, same VRAM.
- Partial CPU/GPU offload collapses decode throughput (64 → 201 tok/s from
  ngl 0 → full): fit the whole model or quantize harder.
- CUDA beats Vulkan by 34% on prefill; they tie on (bandwidth-bound) decode.
- Benchmarks are **thermally guarded** (GPU must cool to ≤ 62 °C between
  runs) — reproducible numbers on a thin laptop, no throttle skew.

- **Custom quantization (Phase 4)**: computed a wikitext importance matrix
  and built three mixed-precision GGUFs with per-tensor overrides.
  **XQ3-boost** beats stock IQ3_M by 1.2% PPL / 9% KL-divergence at equal
  size; **XQ4-boost** matches Q4_K_M quality at −30 MB and +3% decode.
  Validated with KL divergence vs F16 logits and **energy per token**
  (859 mJ/tok F16 → 298 mJ/tok custom — 2.9× more tokens per watt-hour).
- **Shipped**: `deploy/serve.ps1` — tuned OpenAI-compatible serving profiles
  where every flag traces to a measurement.

Full tables and figures: [report/RESULTS.md](report/RESULTS.md) ·
narrative: [report/ANALYSIS.md](report/ANALYSIS.md) ·
interview prep: [INTERVIEW.md](INTERVIEW.md)
