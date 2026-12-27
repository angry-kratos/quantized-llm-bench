# Production serving config for this laptop (RTX 4050 Laptop, 6 GB VRAM).
# Every flag below was chosen from measured sweep data — see report/ANALYSIS.md.
#
#   .\deploy\serve.ps1                 # balanced default (Q4_K_M class)
#   .\deploy\serve.ps1 -Profile quality
#   .\deploy\serve.ps1 -Profile longctx
#
# Serves an OpenAI-compatible API at http://127.0.0.1:8080/v1
param(
    [ValidateSet("balanced", "quality", "longctx")][string]$Profile = "balanced",
    [int]$Port = 8080
)

$root = Split-Path $PSScriptRoot -Parent
$srv = Join-Path $root "runtime\cuda\llama-server.exe"

switch ($Profile) {
    # 191 tok/s decode, ~1.9 GB peak.
    # XQ4-boost: our custom Q4_K_S + q6_K output/embeddings, imatrix-calibrated
    # (30 MB smaller than stock Q4_K_M at about equal quality).
    "balanced" { $model = "models\custom-XQ4-boost.gguf"; $extra = @() }
    # +0.2% PPL vs F16 at 163 tok/s — for quality-sensitive workloads.
    "quality"  { $model = "models\Llama-3.2-1B-Instruct-Q5_K_M.gguf"; $extra = @() }
    # KV cache q8_0 halves cache VRAM; measured cost: −3% decode.
    "longctx"  { $model = "models\custom-XQ4-boost.gguf"
                 $extra = @("-ctk", "q8_0", "-ctv", "q8_0", "-c", "16384") }
}

# Measured wins baked in:
#   -ngl 99  full GPU offload   (partial offload collapses decode: 64->201 tok/s)
#   -fa on   flash attention    (+105% prefill, +7% decode, -80 MiB)
#   -ub 512  micro-batch        (prefill saturation point; 1024 = +260 MiB for 0%)
#   -np 4    separate KV per slot (Q4_K_M TTFT p95 @c4: 338 ms -> 33 ms; +23% throughput)
#            -c is divided by 4, so each request gets 1024 tokens of context
#            (4096 with the longctx profile)
& $srv -m (Join-Path $root $model) `
    --port $Port -c 4096 -ngl 99 -fa on -ub 512 -np 4 --no-webui @extra
