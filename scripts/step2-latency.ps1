<#
Step 2: fence latency vs. matmul time, plus a straggler check.

1. vk_fence : raw Vulkan submit + fence round trip on the iGPU (blocking wait, spin-poll, with a barrier).
2. mm_bench : for each prefill matmul shape of the model at -ub $Ub:
     gpu_tiny   ggml-level submit + fence round trip
     gpu/cpu_full  one whole matmul, $Reps repeats -> median and p99 (p99/median = straggler cost)
     gpu/cpu_tile  one $Tile-row tile (the work-stealing unit)
     both_*     both devices at once (shared power and memory bus)
   and estimates the barrier loss of a fixed split ratio from the concurrent samples.

Shapes default to Qwen2.5-1.5B (hidden 1536, FFN 8960).
Usage: powershell -ExecutionPolicy Bypass -File step2-latency.ps1 [-Ub 512] [-Reps 200] [-Tile 256] [-Force]
#>
param(
    [string]$Backends = 'C:\Users\buzzv\igpu-lab\bin-vulkan',
    [string]$Dev      = 'Vulkan0',
    [int]$Ub          = 512,
    [int]$Reps        = 200,
    [int]$Tile        = 256,
    [int]$Threads     = 0,     # 0 = physical cores - 1
    [string[]]$Shapes = @('ffn_up:q4_K:1536:8960', 'ffn_down:q4_K:8960:1536', 'attn_q:q4_K:1536:1536'),
    [switch]$Force,
    [string]$OutRoot  = (Join-Path (Split-Path $PSScriptRoot -Parent) 'results')
)
$ErrorActionPreference = 'Continue'
$bin = Join-Path (Split-Path $PSScriptRoot -Parent) 'tools\bin'
foreach ($exe in 'vk_fence.exe', 'mm_bench.exe') { if (-not (Test-Path (Join-Path $bin $exe))) { Write-Host "missing $exe; run tools\build.cmd first"; exit 2 } }
$physical = (Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum
if ($Threads -le 0) { $Threads = [math]::Max(1, $physical - 1) }

$runDir = Join-Path $OutRoot ("step2-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $runDir | Out-Null
$log = Join-Path $runDir 'summary.txt'
function Write-Out([string]$m) { Write-Host $m; Add-Content $log $m }

$bgLoad = [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples | Measure-Object CookedValue -Average).Average, 1)
$batt = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
$onAC = (-not $batt) -or ($batt.BatteryStatus -eq 2) -or ($batt.BatteryStatus -ge 6)
Write-Out "# Step 2 - $(Get-Date -Format 'yyyy-MM-dd HH:mm')  (AC=$onAC, background load $bgLoad %, CPU -t $Threads, -ub $Ub, $Reps reps, tile $Tile)"
if (($bgLoad -gt 10 -or -not $onAC) -and -not $Force) { Write-Out 'aborting: machine is not idle or not on AC; pass -Force to run anyway'; exit 2 }

# libomp.dll and the backend DLLs live in the backends folder
$env:PATH = "$Backends;$env:PATH"

Write-Out "`n## Raw Vulkan submit + fence round trip"
& (Join-Path $bin 'vk_fence.exe') --reps 2000 2>&1 | ForEach-Object { Write-Out "$_" }

foreach ($s in $Shapes) {
    $name, $type, $k, $n = $s -split ':'
    Write-Out "`n## $name : $type, k=$k, n=$n, ub=$Ub"
    & (Join-Path $bin 'mm_bench.exe') --dir $Backends --dev $Dev --type $type --k $k --n $n --ub $Ub --tile $Tile --reps $Reps -t $Threads `
        --csv (Join-Path $runDir "$name.csv") 2>&1 | Where-Object { "$_" -notmatch '^(load_backend|ggml_vulkan)' } | ForEach-Object { Write-Out "$_" }
}
Write-Out "`nsaved: $runDir"
