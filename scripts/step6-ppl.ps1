# Step 6 accuracy check: llama-perplexity on the iGPU, step 5 knobs vs step 5 + flash-attention shader options (GGML_VK_FA_OPT) and their tile.
# Context 2048 by default, so attention runs over n_kv up to 2048 like a real long prompt.
# Text: the llama.cpp docs (*.md under docs\ and README.md of the lab checkout), joined. Same text, same chunks on both sides.
# Only the attention kernel changes, so the two perplexities must agree within fp16 noise.
param(
    [string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [string]$Src = 'C:\Users\buzzv\igpu-lab\llama.cpp',
    [string]$Model = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [string]$TileM = '256,64,64,32,16,16,2,2,2,1,16',
    [string]$TileL = '256,128,128,32,64,64,2,4,4,1,64',
    [string]$LMinK = '8192',
    [string]$FaTile = '16,16,4,256,16,1,0',
    [string]$FaTile6 = '16,16,4,256,16,1,0',
    [string]$FaOpt = '19',
    [int]$Ctx = 2048,
    [int]$Chunks = 30,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$out = Join-Path $OutRoot ("step6ppl-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$text = Join-Path $out 'docs.txt'
$files = @(Get-Item (Join-Path $Src 'README.md')) + @(Get-ChildItem (Join-Path $Src 'docs') -Recurse -Filter *.md | Sort-Object FullName)
($files | ForEach-Object { Get-Content $_.FullName -Raw }) -join "`n`n" | Out-File -Encoding utf8 $text
$md = @('# Step 6 perplexity: step 5 knobs vs step 5 + attention shader options', '', "text: llama.cpp README + docs\*.md ($((Get-Item $text).Length) bytes), -c $Ctx -b $Ctx -ub 512 --chunks $Chunks, iGPU", '',
        '| side | perplexity | +/- | time |', '|---|--:|--:|--:|')
foreach ($side in 'step5', 'step6') {
    Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K, Env:GGML_VK_FA_SCALAR, Env:GGML_VK_FA_OPT -ErrorAction SilentlyContinue
    $env:GGML_VK_WT_M = $TileM; $env:GGML_VK_WT_L = $TileL; $env:GGML_VK_WT_L_MIN_K = $LMinK
    if ($side -eq 'step5') { $env:GGML_VK_FA_SCALAR = $FaTile }
    if ($side -eq 'step6') { $env:GGML_VK_FA_SCALAR = $FaTile6; $env:GGML_VK_FA_OPT = $FaOpt }
    Push-Location $Bin
    $t0 = Get-Date
    $log = & .\llama-perplexity.exe -m $Model -dev Vulkan0 -ngl 99 -fa on -c $Ctx -b $Ctx -ub 512 --chunks $Chunks -f $text 2>&1 | Out-String
    $sec = ((Get-Date) - $t0).TotalSeconds
    Pop-Location
    Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K, Env:GGML_VK_FA_SCALAR, Env:GGML_VK_FA_OPT -ErrorAction SilentlyContinue
    $log | Out-File -Encoding ascii (Join-Path $out "$side.log")
    if ($log -match 'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)') { $md += ('| {0} | {1} | {2} | {3:N0} s |' -f $side, $Matches[1], $Matches[2], $sec) }
    else { $md += "| $side | FAILED | | |" }
}
Remove-Item $text
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"

