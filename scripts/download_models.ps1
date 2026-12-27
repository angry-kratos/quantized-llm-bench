# Downloads the stock GGUF variants listed in config.yaml from Hugging Face.
# The custom-*.gguf files were built locally and are not hosted anywhere.
$root = Split-Path $PSScriptRoot -Parent
$m = Join-Path $root "models"
New-Item -ItemType Directory -Force $m | Out-Null
$base = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main"

$files = (Get-Content (Join-Path $root "config.yaml")) |
    Where-Object { $_ -match '^\s*file:\s*(\S+)' } |
    ForEach-Object { $Matches[1] } |
    Where-Object { $_ -notlike 'custom-*' }

foreach ($f in $files) {
    if (Test-Path "$m\$f") { Write-Host "skip $f (exists)"; continue }
    Write-Host "downloading $f"
    curl.exe -fL --retry 3 -o "$m\$f" "$base/$f"
    if ($LASTEXITCODE -ne 0) { throw "download failed: $f" }
}
