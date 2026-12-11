# Step 4 accuracy check: llama-perplexity on the iGPU, default tiles vs tuned tiles (GGML_VK_WT_M, GGML_VK_WT_L, GGML_VK_WT_L_MIN_K).
# Text: the llama.cpp docs (*.md under docs\ and README.md of the lab checkout), joined. Same text, same chunks on both sides.
# The prefill matmuls are the only thing that changes, so the two perplexities must agree within fp16 noise.
param(
    [string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [string]$Src = 'C:\Users\buzzv\igpu-lab\llama.cpp',
    [string]$Model = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [string]$TileM = '256,64,64,32,16,16,2,2,2,1,16',
    [string]$TileL = '256,128,128,32,64,64,2,4,4,1,64',
    [string]$LMinK = '8192',
    [int]$Chunks = 24,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$out = Join-Path $OutRoot ("step4ppl-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$text = Join-Path $out 'docs.txt'
$files = @(Get-Item (Join-Path $Src 'README.md')) + @(Get-ChildItem (Join-Path $Src 'docs') -Recurse -Filter *.md | Sort-Object FullName)
($files | ForEach-Object { Get-Content $_.FullName -Raw }) -join "`n`n" | Out-File -Encoding utf8 $text
$md = @('# Step 4 perplexity: default vs tuned tiles', '', "text: llama.cpp README + docs\*.md ($((Get-Item $text).Length) bytes), -c 512 -b 512 --chunks $Chunks, iGPU", '',
        '| side | perplexity | +/- | time |', '|---|--:|--:|--:|')
foreach ($side in 'default', 'tuned') {
    Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K -ErrorAction SilentlyContinue
    if ($side -eq 'tuned') { $env:GGML_VK_WT_M = $TileM; $env:GGML_VK_WT_L = $TileL; $env:GGML_VK_WT_L_MIN_K = $LMinK }
    Push-Location $Bin
    $t0 = Get-Date
    $log = & .\llama-perplexity.exe -m $Model -dev Vulkan0 -ngl 99 -fa on -c 512 -b 512 -ub 512 --chunks $Chunks -f $text 2>&1 | Out-String
    $sec = ((Get-Date) - $t0).TotalSeconds
    Pop-Location
    Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K -ErrorAction SilentlyContinue
    $log | Out-File -Encoding ascii (Join-Path $out "$side.log")
    if ($log -match 'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)') { $md += ('| {0} | {1} | {2} | {3:N0} s |' -f $side, $Matches[1], $Matches[2], $sec) }
    else { $md += "| $side | FAILED | | |" }
}
Remove-Item $text
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"

