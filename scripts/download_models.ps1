# Downloads all GGUF quant variants listed in config.yaml from Hugging Face.
$root = Split-Path $PSScriptRoot -Parent
$m = Join-Path $root "models"
New-Item -ItemType Directory -Force $m | Out-Null
$base = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main"

$files = (Get-Content (Join-Path $root "config.yaml")) |
    Where-Object { $_ -match '^\s*file:\s*(\S+)' } |
    ForEach-Object { $Matches[1] }

foreach ($f in $files) {
    if (Test-Path "$m\$f") { Write-Host "skip $f (exists)"; continue }
    Write-Host "downloading $f"
    curl.exe -L --retry 3 -o "$m\$f" "$base/$f"
}
