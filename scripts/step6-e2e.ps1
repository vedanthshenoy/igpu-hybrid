# Step 6 end-to-end: llama-bench prefill (and decode) on the iGPU for three sides of the same patched ggml-vulkan.dll:
#   stock  = no knobs (llama.cpp's own tiles and shaders)
#   step5  = tuned matmul tiles (GGML_VK_WT_M, GGML_VK_WT_L, GGML_VK_WT_L_MIN_K) + tuned flash-attention tile (GGML_VK_FA_SCALAR)
#   step6  = step4 matmul tiles + flash-attention shader options (GGML_VK_FA_OPT) + the tile tuned with them (FaTile6)
# Sides rotate every round. Output: results\step6e2e-<time>\runs.csv and summary.md (medians, TTFT = prompt tokens / t/s).
param(
    [string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [string]$Model = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [string]$Dev = 'Vulkan0',
    [string]$TileM = '256,64,64,32,16,16,2,2,2,1,16',
    [string]$TileL = '256,128,128,32,64,64,2,4,4,1,64',
    [string]$LMinK = '8192',
    [string]$FaTile = '16,16,4,256,16,1,0',
    [string]$FaTile6 = '16,16,4,256,16,1,0',
    [string]$FaOpt = '19',
    [string]$Prompts = '512,1024,2048,4096',
    [int]$Gen = 64,
    [int]$Rounds = 3,
    [int]$Reps = 2,
    [int]$MinFreeMB = 900,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$knobs = 'GGML_VK_WT_M', 'GGML_VK_WT_L', 'GGML_VK_WT_L_MIN_K', 'GGML_VK_FA_SCALAR', 'GGML_VK_FA_OPT'
function Clear-Knobs { foreach ($k in $knobs) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
function Set-Side($side) {
    Clear-Knobs
    if ($side -ne 'stock') { $env:GGML_VK_WT_M = $TileM; $env:GGML_VK_WT_L = $TileL; $env:GGML_VK_WT_L_MIN_K = $LMinK }
    if ($side -eq 'step5') { $env:GGML_VK_FA_SCALAR = $FaTile }
    if ($side -eq 'step6') { $env:GGML_VK_FA_SCALAR = $FaTile6; $env:GGML_VK_FA_OPT = $FaOpt }
}
Clear-Knobs
$out = Join-Path $OutRoot ("step6e2e-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$rows = New-Object System.Collections.Generic.List[object]
function Get-Free { [int](Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue }
function Get-Load { [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 2).CounterSamples | Measure-Object CookedValue -Average).Average, 1) }
$sides = @('stock', 'step5', 'step6')

for ($r = 1; $r -le $Rounds; $r++) {
    $order = $sides[(($r - 1) % 3)..2] + $(if ((($r - 1) % 3) -gt 0) { $sides[0..((($r - 1) % 3) - 1)] } else { @() })
    foreach ($side in $order) {
        $free = Get-Free; $load = Get-Load
        if ($free -lt $MinFreeMB) { Write-Host "round $r ${side}: only $free MB free, waiting 30 s"; Start-Sleep 30; $free = Get-Free }
        Set-Side $side
        Push-Location $Bin
        $json = & .\llama-bench.exe -m $Model -dev $Dev -ngl 99 -fa 1 -ub 512 -t 1 -p $Prompts -n $Gen -r $Reps -o json 2>$null | Out-String
        Pop-Location
        Clear-Knobs
        $json | Out-File -Append -Encoding ascii (Join-Path $out 'raw.json.txt')
        $res = $null; try { $res = $json | ConvertFrom-Json } catch { }
        if (-not $res) { Write-Host "round $r ${side}: llama-bench FAILED"; continue }
        foreach ($t in $res) {
            $test = if ($t.n_prompt -gt 0) { "pp$($t.n_prompt)" } else { "tg$($t.n_gen)" }
            $rows.Add([pscustomobject]@{ round = $r; side = $side; test = $test; tps = [math]::Round($t.avg_ts, 2); sd = [math]::Round($t.stddev_ts, 2); bg_load = $load; free_mb = $free })
        }
        Write-Host ("round {0} {1,-5} load {2}% free {3} MB: {4}" -f $r, $side, $load, $free, (($res | ForEach-Object { '{0}={1:N1}' -f $(if ($_.n_prompt -gt 0) { "pp$($_.n_prompt)" } else { "tg$($_.n_gen)" }), $_.avg_ts }) -join ' '))
    }
}
$rows | Export-Csv -NoTypeInformation (Join-Path $out 'runs.csv')
function Get-Median($v) { $s = @($v | Sort-Object); $n = $s.Count; if (-not $n) { return $null }; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
$md = @("# Step 6 end-to-end: stock vs step 5 vs step 5 + attention shader options ($Rounds rounds x $Reps reps, medians, -ub 512 -fa 1)", '',
        '| test | stock t/s | step5 t/s | step6 t/s | step6 vs stock | step6 vs step5 | TTFT stock s | TTFT step5 s | TTFT step6 s |', '|---|--:|--:|--:|--:|--:|--:|--:|--:|')
foreach ($test in ($rows.test | Select-Object -Unique)) {
    $v = @{}; foreach ($s in $sides) { $v[$s] = Get-Median ($rows | Where-Object { $_.side -eq $s -and $_.test -eq $test }).tps }
    if ($test -like 'pp*') { $n = [int]$test.Substring(2); $md += ('| {0} | {1:N1} | {2:N1} | {3:N1} | {4:N2}x | {5:N2}x | {6:N2} | {7:N2} | {8:N2} |' -f $test, $v.stock, $v.step5, $v.step6, ($v.step6 / $v.stock), ($v.step6 / $v.step5), ($n / $v.stock), ($n / $v.step5), ($n / $v.step6)) }
    else { $md += ('| {0} | {1:N2} | {2:N2} | {3:N2} | {4:N2}x | {5:N2}x | | | |' -f $test, $v.stock, $v.step5, $v.step6, ($v.step6 / $v.stock), ($v.step6 / $v.step5)) }
}
$md += '', "step5: GGML_VK_WT_M=$TileM, GGML_VK_WT_L=$TileL, GGML_VK_WT_L_MIN_K=$LMinK, GGML_VK_FA_SCALAR=$FaTile", "step6: same matmul knobs + GGML_VK_FA_SCALAR=$FaTile6 + GGML_VK_FA_OPT=$FaOpt", 'bg load / free RAM per run: see runs.csv'
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"
