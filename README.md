# Quantized LLM inference on a 6 GB laptop GPU

A benchmark of Llama-3.2-1B-Instruct at 8 precisions (F16 down to IQ3_M) on
one RTX 4050 Laptop GPU with [llama.cpp](https://github.com/ggml-org/llama.cpp).
It answers one question: how much speed and memory does each step of
quantization buy, and how much quality does it cost?

**Q4_K_M against F16:**

| | F16 | Q4_K_M | change |
|---|---|---|---|
| Decode, tok/s (tg128) | 67.22 | 186.18 | 2.8x |
| Peak VRAM, whole GPU, MiB | 3582 | 1967 | -45% |
| Peak VRAM minus desktop use, MiB | 2787 | 1180 | -58% |
| Perplexity, wikitext-2 | 12.183 | 12.6726 | +4% |
| Inter-token latency p50, 1 client, ms | 15.2 | 5.7 | -62% |
| Total tok/s, 4 clients | 210.39 | 436.65 | 2.1x |
| Energy, mJ per token | 859.2 | 329.2 | -62% |

Every row is computed from the raw files in [`results/`](results), and CI
checks that this table still matches them. All 8 precisions:
[report/RESULTS.md](report/RESULTS.md). What they mean:
[report/ANALYSIS.md](report/ANALYSIS.md).

![Quality against file size](report/figures/quality_pareto.png)

## Check the numbers (no GPU, no model download)

```
git clone https://github.com/angry-kratos/quantized-llm-bench.git
cd quantized-llm-bench
pip install -r requirements.txt
python -m bench.check_claims                 # recomputes the table above
python -m bench.make_report --backend cuda   # rebuilds report/RESULTS.md and the figures
```

Needs Python 3.11 or newer.

## Run it again (Windows, NVIDIA GPU, about 8 GB of downloads)

```powershell
.\scripts\download_runtime.ps1     # llama.cpp b11026: CUDA 12.4, Vulkan and CPU builds
.\scripts\download_models.ps1      # the 8 stock GGUF files
.\scripts\run_all.ps1              # every benchmark, then the report
```

This overwrites the JSON files in `results/`. `git diff results/` then shows
your machine against mine. `run_all.ps1 -Custom` also measures the custom
quants, if you have built them.

## What is measured

| Question | Tool | Numbers |
|---|---|---|
| Offline speed | `llama-bench`, 3 repetitions | prompt tok/s (pp512, pp2048), decode tok/s (tg128) |
| Serving latency | `llama-server` and a streaming client | time to first token, inter-token latency, total tok/s at 1, 4 and 8 clients |
| Memory | `nvidia-smi` sampled every 150 ms | peak VRAM while each benchmark runs |
| Quality | `llama-perplexity` | wikitext-2 perplexity, KL divergence against F16 |
| Energy | `nvidia-smi` power, sampled every 100 ms | mJ per generated token |

```mermaid
flowchart LR
    C[config.yaml<br/>variants and parameters] --> R[bench/run_*.py]
    T[thermal guard<br/>wait until GPU is at 62 C or less] --> R
    R --> L[llama.cpp b11026<br/>bench, server, perplexity]
    V[nvidia-smi sampler] --> J
    L --> J[results/*.json]
    J --> M[bench/make_report.py] --> P[report/RESULTS.md<br/>and figures]
    J --> K[bench/check_claims.py] --> D[README table]
```

A 1B model fits on the GPU at every precision here, so the comparison shows
the effect of quantization and not of moving layers to the CPU.

## Other findings

- **Q5_K_M costs almost nothing**: +0.16% perplexity for 2.4x the decode speed
  of F16. Quality starts to drop at 4 bits and falls faster at 3.
- **Flash attention doubles prompt speed** (5.8k to 11.9k tok/s, pp2048).
  A micro-batch above 512 only costs memory.
- **Splitting the model across CPU and GPU is slow**: decode goes from 64 tok/s
  with no layers on the GPU to 201 with all of them.
- **CUDA is 34% faster than Vulkan on prompts**; decode is about equal.
- **An explicit `-np 4` cut p95 time to first token from 338 to 33 ms** at 4
  clients. The default server also has 4 slots, so slots are not the reason;
  [section 7](report/ANALYSIS.md) has the likely one and what it costs.
- **Custom mixed-precision quants**: at 3 bits, keeping `attn_v` and the output
  layer at higher precision lowered perplexity by 1.2% and KL divergence by 9%
  against stock IQ3_M at the same size. At 4 bits there was no clear gain.

`deploy/serve.ps1` starts the server with the flags chosen from these runs.

## Limits

- One model, one laptop, one llama.cpp build. The percentages may not carry
  over to bigger models or other GPUs.
- Q4_K_M decode ranged from 186 to 202 tok/s between runs on the same day.
  Differences of a few percent between variants are noise.
- Latency uses 16 requests per level, so p95 is close to the slowest request.
- Perplexity uses 32 chunks of 2,048 tokens, not the full test set, and says
  nothing about instruction following.
- Energy averages power over the whole process, including model load. Use it
  to compare variants, not as an absolute.
- The custom quants cannot be rebuilt from this repository yet. The recipes are
  in `config.yaml` and [section 9](report/ANALYSIS.md), the exact
  `llama-imatrix` and `llama-quantize` commands are not.

## Layout

```
config.yaml     variants and benchmark parameters
bench/          one run_*.py per benchmark, make_report.py, check_claims.py
results/        raw JSON, as published
report/         generated tables and figures, written analysis
scripts/        downloads and the full run
deploy/         llama-server start script
```

MIT licence.
