# Step 8 end-to-end: llama-bench prefill (and decode) on the iGPU, three sides of the same patched ggml-vulkan.dll:
#   stock = no knobs
#   step6 = Step 4 matmul tiles (large tile for K >= 8192) + Step 6 attention tile and shader options
#   step8 = step6 + GGML_VK_MM_OPT=1 (f16 matmul accumulators kept as uint across the k loop) + large tile for weights with >= 1024 rows instead of K >= 8192
# Sides rotate every round. Part 2: llama-perplexity for step6 and step8 (skip with -NoPpl).
# Output: results\step8e2e-<Tag>-<time>\runs.csv, summary.md, ppl logs.
param(
    [string]$Model = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [int]$Hs = 128,
    [string]$FaTile = '8,16,2,128,16,0,0',
    [string]$Tag = 'qwen15b',
    [string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [string]$Src = 'C:\Users\buzzv\igpu-lab\llama.cpp',
    [string]$Dev = 'Vulkan0',
    [string]$TileM = '256,64,64,32,16,16,2,2,2,1,16',
    [string]$TileL = '256,128,128,32,64,64,2,4,4,1,64',
    [string]$FaOpt = '19',
    [string]$MmOpt = '1',
    [string]$LMinM = '1024',
    [string]$Prompts = '512,1024,2048,4096',
    [int]$Gen = 64,
    [int]$Rounds = 3,
    [int]$Reps = 2,
    [int]$MinFreeMB = 900,
    [switch]$NoPpl,
    [int]$Ctx = 2048,
    [int]$Chunks = 30,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$hsKnob = "GGML_VK_FA_SCALAR_HS$Hs"
$knobs = 'GGML_VK_WT_M', 'GGML_VK_WT_L', 'GGML_VK_WT_L_MIN_K', 'GGML_VK_WT_L_MIN_M', 'GGML_VK_FA_SCALAR', 'GGML_VK_FA_OPT', 'GGML_VK_MM_OPT', $hsKnob
function Clear-Knobs { foreach ($k in $knobs) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
function Set-Side([string]$side) {
    Clear-Knobs
    if ($side -eq 'stock') { return }
    $env:GGML_VK_WT_M = $TileM; $env:GGML_VK_WT_L = $TileL
    Set-Item "Env:$hsKnob" $FaTile; $env:GGML_VK_FA_OPT = $FaOpt
    if ($side -eq 'step6') { $env:GGML_VK_WT_L_MIN_K = '8192' }
    if ($side -eq 'step8') { $env:GGML_VK_WT_L_MIN_M = $LMinM; $env:GGML_VK_MM_OPT = $MmOpt }
}
function Get-Free { [int](Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue }
function Get-Load { [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 2).CounterSamples | Measure-Object CookedValue -Average).Average, 1) }
function Get-Median($v) { $s = @($v | Sort-Object); $n = $s.Count; if (-not $n) { return $null }; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }

Clear-Knobs
$out = Join-Path $OutRoot ("step8e2e-$Tag-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$sides = [string[]]@('stock', 'step6', 'step8')
$ns = $sides.Count
$rows = New-Object System.Collections.Generic.List[object]

for ($r = 1; $r -le $Rounds; $r++) {
    $order = [string[]]@(for ($j = 0; $j -lt $ns; $j++) { $sides[($j + $r - 1) % $ns] })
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

$md = @("# Step 8 $Tag end-to-end: $(Split-Path $Model -Leaf) ($Rounds rounds x $Reps reps, medians, -ub 512 -fa 1)", '',
        '| test | stock t/s | step6 t/s | step8 t/s | step8 vs stock | step8 vs step6 | TTFT stock s | TTFT step6 s | TTFT step8 s |', '|---|--:|--:|--:|--:|--:|--:|--:|--:|')
foreach ($test in ($rows.test | Select-Object -Unique)) {
    $v = @{}; foreach ($s in $sides) { $v[$s] = Get-Median ($rows | Where-Object { $_.side -eq $s -and $_.test -eq $test }).tps }
    if ($test -like 'pp*') { $n = [int]$test.Substring(2); $md += ('| {0} | {1:N1} | {2:N1} | {3:N1} | {4:N2}x | {5:N2}x | {6:N2} | {7:N2} | {8:N2} |' -f $test, $v.stock, $v.step6, $v.step8, ($v.step8 / $v.stock), ($v.step8 / $v.step6), ($n / $v.stock), ($n / $v.step6), ($n / $v.step8)) }
    else { $md += ('| {0} | {1:N2} | {2:N2} | {3:N2} | {4:N2}x | {5:N2}x | | | |' -f $test, $v.stock, $v.step6, $v.step8, ($v.step8 / $v.stock), ($v.step8 / $v.step6)) }
}
$md += '', "step6: GGML_VK_WT_M=$TileM, GGML_VK_WT_L=$TileL, GGML_VK_WT_L_MIN_K=8192, $hsKnob=$FaTile, GGML_VK_FA_OPT=$FaOpt",
       "step8: GGML_VK_WT_M=$TileM, GGML_VK_WT_L=$TileL, GGML_VK_WT_L_MIN_M=$LMinM, GGML_VK_MM_OPT=$MmOpt, $hsKnob=$FaTile, GGML_VK_FA_OPT=$FaOpt", 'bg load / free RAM per run: see runs.csv'

if (-not $NoPpl) {
    $text = Join-Path $out 'docs.txt'
    $files = @(Get-Item (Join-Path $Src 'README.md')) + @(Get-ChildItem (Join-Path $Src 'docs') -Recurse -Filter *.md | Sort-Object FullName)
    ($files | ForEach-Object { Get-Content $_.FullName -Raw }) -join "`n`n" | Out-File -Encoding utf8 $text
    $md += '', "## Perplexity (llama.cpp README + docs\*.md, -c $Ctx -b $Ctx -ub 512 --chunks $Chunks, iGPU)", '', '| side | perplexity | +/- | time |', '|---|--:|--:|--:|'
    foreach ($side in 'step6', 'step8') {
        Set-Side $side
        Push-Location $Bin
        $t0 = Get-Date
        $log = & .\llama-perplexity.exe -m $Model -dev $Dev -ngl 99 -fa on -c $Ctx -b $Ctx -ub 512 --chunks $Chunks -f $text 2>&1 | Out-String
        $sec = ((Get-Date) - $t0).TotalSeconds
        Pop-Location
        Clear-Knobs
        $log | Out-File -Encoding ascii (Join-Path $out "ppl-$side.log")
        if ($log -match 'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)') { $md += ('| {0} | {1} | {2} | {3:N0} s |' -f $side, $Matches[1], $Matches[2], $sec) }
        else { $md += "| $side | FAILED | | |" }
        Write-Host "ppl ${side}: $($md[-1])"
    }
    Remove-Item $text
}
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"
