# Runs the full benchmark suite and regenerates the report.
param([ValidateSet("cuda","cpu")][string]$Backend = "cuda")

$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
python -m bench.run_throughput --backend $Backend
python -m bench.run_latency    --backend $Backend
python -m bench.run_perplexity --backend $Backend
python -m bench.run_tuning     --backend $Backend
python -m bench.make_report    --backend $Backend
Write-Host "done — see report\RESULTS.md"
