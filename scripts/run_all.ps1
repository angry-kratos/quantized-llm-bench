# Runs the full benchmark suite and regenerates the report.
#   .\scripts\run_all.ps1            stock quants
#   .\scripts\run_all.ps1 -Custom    also the custom-*.gguf files (must exist in models\)
# Keep this file ASCII: Windows PowerShell 5.1 reads it with the ANSI code page.
param(
    [ValidateSet("cuda","cpu")][string]$Backend = "cuda",
    [switch]$Custom
)

$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$set = if ($Custom) { "all" } else { "stock" }

function Invoke-Bench {
    python -m @args
    if ($LASTEXITCODE -ne 0) { throw "failed: python -m $args" }
}

Invoke-Bench bench.run_throughput --backend $Backend
Invoke-Bench bench.run_latency    --backend $Backend
Invoke-Bench bench.run_perplexity --backend $Backend
Invoke-Bench bench.run_tuning     --backend $Backend
if ($Custom) {
    Invoke-Bench bench.run_throughput --backend $Backend --set custom --tag custom
    Invoke-Bench bench.run_perplexity --backend $Backend --set custom --tag custom
}
if ($Backend -eq "cuda") {
    Invoke-Bench bench.run_backends
    Invoke-Bench bench.run_showdown
    Invoke-Bench bench.run_kld    --set $set
    Invoke-Bench bench.run_energy --set $set
}
Invoke-Bench bench.make_report --backend $Backend
Write-Host "done: see report\RESULTS.md"
