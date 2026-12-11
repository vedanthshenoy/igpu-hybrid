<#
Step 3: would a CPU + iGPU split actually improve prefill / time to first token?

1. tools\bin\hybrid_prefill.exe runs every matmul of one ubatch with the model's real weights,
   split between the CPU and the iGPU under several schedules (see the .cpp header), after a
   correctness check against an f64 reference. Cold-start bursts (after $Idle s of idle) and
   interleaved steady-state rounds.
2. llama-bench measures real iGPU-only prefill time at several prompt lengths.
3. Projection per prompt length P (Amdahl, nothing hidden):
     ubatches        = P / Ub
     igpu_matmul     = ubatches * gpu_layer pass time            (harness)
     non_matmul      = llama-bench prefill time - igpu_matmul     (norms, rope, attention... stay on the iGPU)
     hybrid TTFT     = non_matmul + ubatches * hybrid pass time   (harness, same thermal state)
   TTFT here = prefill time; the first decoded token adds the same ~70 ms in every case.

Usage: powershell -ExecutionPolicy Bypass -File step3-ttft.ps1 [-Threads 5] [-Prompts 512,1024,2048,4096] [-Force]
#>
param(
    [string]$Backends = 'C:\Users\buzzv\igpu-lab\bin-vulkan',
    [string]$Model    = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [string]$Dev      = 'Vulkan0',
    [int]$Ub          = 512,
    [int]$Threads     = 0,
    [int]$Tile        = 128,
    [int[]]$Prompts   = @(512, 1024, 2048, 4096),
    [int]$Rounds      = 5,
    [int]$Warmup      = 90,
    [int]$Idle        = 60,
    [switch]$Force,
    [string]$OutRoot  = (Join-Path (Split-Path $PSScriptRoot -Parent) 'results')
)
$ErrorActionPreference = 'Continue'
$bin = Join-Path (Split-Path $PSScriptRoot -Parent) 'tools\bin'
if (-not (Test-Path (Join-Path $bin 'hybrid_prefill.exe'))) { Write-Host 'missing hybrid_prefill.exe; run tools\build.cmd'; exit 2 }
$physical = (Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum
if ($Threads -le 0) { $Threads = [math]::Max(1, $physical - 1) }
$runDir = Join-Path $OutRoot ("step3-t$Threads-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $runDir | Out-Null
$log = Join-Path $runDir 'harness.txt'

$bgLoad = [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples | Measure-Object CookedValue -Average).Average, 1)
$avail = [math]::Round((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue)
$batt = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
$onAC = (-not $batt) -or ($batt.BatteryStatus -eq 2) -or ($batt.BatteryStatus -ge 6)
Write-Host "pre-flight: AC=$onAC, background load $bgLoad %, available RAM $avail MB, CPU -t $Threads"
if ((-not $onAC -or $bgLoad -gt 10 -or $avail -lt 2000) -and -not $Force) { Write-Host 'aborting: need AC, idle CPU and >= 2.0 GB available RAM (or -Force)'; exit 2 }

# ---- 1. harness
$env:PATH = "$Backends;$env:PATH"
$t0 = Get-Date
& (Join-Path $bin 'hybrid_prefill.exe') --model $Model --dir $Backends --dev $Dev -t $Threads --ub $Ub --tile $Tile `
    --rounds $Rounds --warmup $Warmup --cold 'gpu_layer,ffn_tp,gpu_layer' --cold-passes ([int]($Prompts | Measure-Object -Maximum).Maximum / $Ub) --idle $Idle `
    --csv (Join-Path $runDir 'passes.csv') 2>&1 |
    Where-Object { "$_" -notmatch '^(load_backend|ggml_vulkan|warp size|repack:)' } | ForEach-Object { Write-Host "$_"; Add-Content $log "$_" }
Write-Host ("harness took {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds)
$res = @{}
foreach ($l in Get-Content $log) { if ($l -match '^RESULT steady mode=(\S+) median_ms=([\d.]+)') { $res[$Matches[1]] = [double]$Matches[2] } }
$cold = @(Get-Content $log | Where-Object { $_ -match '^RESULT cold' })
if (-not $res.ContainsKey('gpu_layer')) { Write-Host 'harness did not produce results'; exit 1 }

# ---- 2. llama-bench iGPU prefill (same warm state as the steady rounds)
Push-Location $Backends
$json = & .\llama-bench.exe -m $Model -dev $Dev -ngl 99 -t 1 -fa 1 -ub $Ub -p ($Prompts -join ',') -n 0 -r 3 -o json 2>$null | Out-String
Pop-Location
$json | Set-Content (Join-Path $runDir 'llama-bench.json')
$bench = @{}; foreach ($t in ($json | ConvertFrom-Json)) { $bench[[int]$t.n_prompt] = [double]$t.avg_ts }

# ---- 3. projection
$modes = @('fixed', 'fixed_global', 'fixed_bad', 'guided', 'guided_bad', 'steal1', 'fixed_copy', 'guided_copy', 'ffn_tp')
$md = @("# Step 3: projected prefill time (TTFT) with a CPU + iGPU split - $(Get-Date -Format 'yyyy-MM-dd HH:mm')", '',
        "Real weights ($(Split-Path $Model -Leaf)), -ub $Ub, CPU -t $Threads, tile $Tile rows. Pre-flight: AC=$onAC, load $bgLoad %.", '',
        '## Matmuls of one ubatch (harness, steady state, median of rounds)', '',
        '| schedule | ms per ubatch | vs iGPU (gpu_layer) |', '|---|--:|--:|')
foreach ($m in @('gpu_layer', 'gpu_mm', 'cpu_mm') + $modes) { if ($res.ContainsKey($m)) { $md += ('| {0} | {1:N1} | {2:N3}x |' -f $m, $res[$m], ($res['gpu_layer'] / $res[$m])) } }
$md += @('', '## Prefill time by prompt length', '',
         'Realistic schedules include every transfer. `guided` (no copies) is the zero-copy ideal for a per-matmul row split.', '',
         '| prompt | iGPU today (llama-bench) | matmul share | row split, fixed_copy | row split, guided_copy | row split, zero-copy ideal | **ffn_tp** | ffn_tp speedup |',
         '|--:|--:|--:|--:|--:|--:|--:|--:|')
foreach ($P in $Prompts) {
    if (-not $bench.ContainsKey($P)) { continue }
    $tg = $P / $bench[$P]; $nb = $P / $Ub; $mm = $nb * $res['gpu_layer'] / 1000; $non = $tg - $mm
    $f = { param($m) $non + $nb * $res[$m] / 1000 }
    $fc = & $f 'fixed_copy'; $gc = & $f 'guided_copy'; $g0 = & $f 'guided'; $tp = & $f 'ffn_tp'
    $md += ('| {0} | {1:N2} s | {2:P0} | {3:N2} s | {4:N2} s | {5:N2} s | **{6:N2} s** | **{7:N2}x** |' -f $P, $tg, ($mm / $tg), $fc, $gc, $g0, $tp, ($tg / $tp))
}
$md += @('', '## Cold start (after idle; matmuls of the longest prompt, back to back)', '')
foreach ($c in $cold) { $md += "- $($c -replace '^RESULT cold ', '')" }
$md += @('', '## Correctness (real weights; relative error)', '')
foreach ($l in Get-Content $log) { if ($l -match '^check ') { $md += "- $($l -replace '^check\s+', '')" } }
$md | Set-Content -Encoding utf8 (Join-Path $runDir 'summary.md')
$md | ForEach-Object { Write-Host $_ }
Write-Host "saved: $runDir"
