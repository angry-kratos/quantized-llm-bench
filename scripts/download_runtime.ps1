# Downloads llama.cpp prebuilt Windows binaries (CUDA 12.4, Vulkan, CPU) into runtime/.
param([string]$Build = "b11026")

$root = Split-Path $PSScriptRoot -Parent
$rt = Join-Path $root "runtime"
New-Item -ItemType Directory -Force $rt | Out-Null
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$Build"

curl.exe -fsSL -o "$rt\llama-cuda.zip" "$base/llama-$Build-bin-win-cuda-12.4-x64.zip"
curl.exe -fsSL -o "$rt\cudart.zip"     "$base/cudart-llama-bin-win-cuda-12.4-x64.zip"
curl.exe -fsSL -o "$rt\llama-vulkan.zip" "$base/llama-$Build-bin-win-vulkan-x64.zip"
curl.exe -fsSL -o "$rt\llama-cpu.zip"  "$base/llama-$Build-bin-win-cpu-x64.zip"

Expand-Archive "$rt\llama-cuda.zip" "$rt\cuda" -Force
Expand-Archive "$rt\cudart.zip"     "$rt\cuda" -Force
Expand-Archive "$rt\llama-vulkan.zip" "$rt\vulkan" -Force
Expand-Archive "$rt\llama-cpu.zip"  "$rt\cpu"  -Force
Write-Host "runtime ready: $rt\cuda, $rt\vulkan, $rt\cpu"
