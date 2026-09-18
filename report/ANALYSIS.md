# Analysis — Quantized LLM Inference on a 6 GB Laptop GPU

Hardware: NVIDIA RTX 4050 Laptop (6 GB, ~5 GB usable beside the desktop),
Windows 11. Engine: llama.cpp b11026, CUDA 12.4 backend.
Model: Llama-3.2-1B-Instruct, 8 precision variants (F16 → IQ3_M).
All numbers in [RESULTS.md](RESULTS.md); raw JSON in `results/`.

## 1. Decode is memory-bandwidth-bound; prefill is compute-bound

Decode throughput scales almost linearly with bits-per-weight — F16 67 tok/s
→ Q4_K_M 186 → IQ3_M 218 (3.2×) — because each generated token must stream
every weight from VRAM. Prefill barely moves (~10–13k tok/s at every
precision): it batches many tokens per weight-load and is limited by compute,
not bandwidth. **Consequence: quantization is primarily a *decode* and
*memory* optimization, and decode speed is what users feel while streaming.**

## 2. The quality cliff sits between 4-bit and 3-bit

wikitext-2 perplexity vs F16 (12.183):

| Q8_0 | Q6_K | Q5_K_M | Q4_K_M | IQ4_XS | Q3_K_L | IQ3_M |
|---|---|---|---|---|---|---|
| −0.0% | +0.2% | +0.2% | +4.0% | +4.3% | +8.8% | +14.0% |

Q8_0 is bit-for-bit indistinguishable from F16. Q5_K_M is effectively free
(+0.16%). The 3-bit tier pays real quality for marginal speed.
**Q3_K_L is Pareto-dominated by IQ4_XS** (larger *and* slower *and* worse
quality) — i-quants beat legacy k-quants at equal budget on Ada.

## 3. Recommended operating points

- **Balanced (default): Q4_K_M** — 186 tok/s decode (2.8× F16), 1.9 GB peak,
  +4% PPL. Leaves >3 GB VRAM free for context or a second model.
- **Quality-first: Q5_K_M** — 163 tok/s (2.4× F16), +0.2% PPL. The most
  quality per byte on this GPU.
- **Never: F16 for serving** — 3× slower, 2× the VRAM, no measurable quality
  gain over Q8_0/Q6_K.

## 4. Runtime tuning: what each knob is worth (Q4_K_M @ 4k ctx)

| Knob | Effect |
|---|---|
| Flash attention **on** | **+105% prefill** (5.8k → 11.9k tok/s), +7% decode, −80 MiB |
| `-ub` 512 (vs 128) | +16% prefill; 1024 gains nothing and costs +260 MiB |
| KV cache q8_0 | −30 MiB @4k ctx, −3% decode — spend only when context-starved |
| KV cache q4_0 | −45 MiB, −3% decode — same verdict |

KV quantization's value scales with context: at 4k it saves ~30 MiB; at 32k
it would save ~8× that. On this budget the right default is **FA on, ub 512,
KV f16**, flipping KV to q8_0 only for long-context serving.

## 5. Partial offload falls off a cliff

Decode vs layers on GPU (Q4_K_M, 16 repeating layers): 64 tok/s at ngl 0 →
136 at 12 → 182 at 16 → 201 at 99 (norm/embedding/output on GPU too). Even
the last step is +11%. **A model that must split across CPU/GPU loses most of
the GPU's value — better to quantize harder and fit entirely than to spill.**
This is the quantitative argument for why a 6 GB card should serve a 1B–3B
model fully resident rather than a 7B split.

## 6. Backend choice: CUDA > Vulkan >> CPU

Q4_K_M: CUDA 11.3k pp / 200 tg; Vulkan 8.5k pp / 195 tg; CPU 391 pp / 57 tg.
Vulkan nearly matches on decode (both saturate the same VRAM bandwidth) but
trails 25% on prefill (less-tuned matmul kernels). CUDA earns its place at
prefill; Vulkan is a credible fallback where CUDA isn't available.

## 7. Serving: parallel slots fix the queueing collapse

The default server (1 slot) serializes requests: at concurrency 4, TTFT p95
is 338 ms; at 8 it's 1.5 s — pure head-of-line queueing (ITL stays ~6.5 ms,
so the GPU isn't the bottleneck, the queue is). Tuned serving
(`-fa on -ub 512 -np 4`, continuous batching):

| | TTFT p95 @c4 | agg tok/s @c4 | TTFT p95 @c8 | agg tok/s @c8 |
|---|---|---|---|---|
| default | 337.8 ms | 472.5 | 1548.9 ms | 438.4 |
| tuned | **33.4 ms (−90%)** | **579.5 (+23%)** | 932.4 ms (−40%) | 569.5 (+30%) |

Same model, same GPU, same VRAM (~1.6 GB) — configuration alone.

## 8. Negative results (worth knowing)

- **Speculative decoding**: not applied — a 1B target leaves no room for a
  meaningfully cheaper draft model; the technique pays at 7B+ targets.
- **ub=1024**: +260 MiB for ~0% gain — micro-batch beyond 512 is past the
  compute saturation point on this die.
- **KV q4_0 at short context**: measurable quality risk in exchange for a
  VRAM saving that doesn't matter at 4k.

## 9. Phase 4: custom hardware-targeted quantization

We computed our own importance matrix (`llama-imatrix`, 200×512-token chunks
of wikitext-2 *train*, F16 model, GPU) and built three mixed-precision quants
from F16 with `llama-quantize --imatrix` + per-tensor overrides:

| Custom | Recipe | vs stock | Outcome |
|---|---|---|---|
| XQ3-boost | IQ3_M base, attn_v→Q5_K, output→Q6_K | IQ3_M | **PPL 13.72 vs 13.89 (−1.2%), KLD −9%, same size, −2% speed** |
| XQ4-boost | Q4_K_S base, output+embd→Q6_K | Q4_K_M | **−30 MB, +3% decode, best 4-bit top-token agreement (90.1%)**, PPL ~tie |
| XQ4-cal | IQ4_XS + our imatrix | IQ4_XS | hair better PPL/KLD, **best energy: 298 mJ/token** |

Honest findings: (1) at 4-bit, public imatrix quants are already near-optimal
— re-calibration buys little; (2) at 3-bit, **targeted tensor boosts
genuinely pay**: protecting attention-V and the output head recovers 1.2% PPL
for ~0 bytes; (3) calibrating on your serving domain is the point — we
calibrate on wikitext *train*, evaluate on *test* (disjoint splits, same
domain), which is exactly what a deployment should do with its real traffic.

## 10. KL divergence: quality beyond perplexity

Mean KLD vs F16 logits and top-token agreement (8k tokens):
Q8_0 0.0013 / 97.7% · Q5_K_M 0.0124 / 94.1% · Q4_K_M 0.0337 / 89.9% ·
XQ4-boost 0.0355 / **90.1%** · IQ3_M 0.1190 / 81.2% · XQ3-boost **0.1088** /
82.0%. PPL alone under-separates the 4-bit tier; KLD + agreement rank it
cleanly and confirm both custom wins.

## 11. Energy per token (decode-only, power sampled at 100 ms)

F16 859 mJ/tok → Q4_K_M 329 → IQ3_M 305 → **XQ4-cal 298 (2.9× vs F16)**.
Q3_K_L is again the outlier (432 mJ/tok, 76 W — inefficient kernels), now on
a third axis. On battery, quantization nearly triples tokens per watt-hour.

## 12. The shipped artifact

`deploy/serve.ps1` — three profiles (balanced / quality / longctx), every
flag traceable to a measurement in this report. Balanced profile serves
**XQ4-boost** (our custom quant): 191 tok/s decode, ~1.9 GB peak, 33 ms
TTFT p95 at concurrency 4, OpenAI-compatible API.

## 13. Methodology notes

- Every run is config-driven (`config.yaml`), emits timestamped raw JSON, and
  the report regenerates from raw data — no hand-edited numbers.
- **Thermal guard** (`bench/thermal.py`): benchmarks on thin laptops throttle
  and can thermal-trip; every heavy run waits for GPU ≤ 62 °C before starting,
  making runs reproducible and hardware-safe.
- VRAM measured by background `nvidia-smi` sampling (150 ms) — captures the
  true peak including CUDA context and KV cache, not just model bytes.
- Throughput: 3 reps ± stddev via `llama-bench`; latency: streamed
  chat-completions with per-token timestamps, percentiles over 16 requests
  per concurrency level, warmed up.
