<#
Step 1: steady-state test of the combined CPU + iGPU throughput.

Question: if the CPU and the iGPU each run prefill at the same time, sharing one
power budget and one memory bus, is the total throughput higher than the best
single device on its own? Two independent processes are an upper bound for a
real CPU/iGPU split, because they never wait for each other.

Phases (each one is a fresh llama-bench process, pp only):
  calibrate     : -r 3 per device, to size the later runs
  igpu_solo     : iGPU alone, warm up for $Warmup s, then measure for $Measure s
  cpu_solo      : CPU alone with -t (physical cores - 1), same warm-up and measurement
  cpu_solo_full : CPU alone with -t (physical cores), the best CPU-only result
  concurrent    : iGPU alone for $Warmup s, then the CPU (-t cores-1) joins;
                  keep only the second half of the time both were running

Timing: llama-bench --progress prints "prompt run k/R" to stderr when each
repetition starts. The script reads that output every ~50 ms and timestamps
it, then takes each sample's exact duration from samples_ns in the JSON. That
gives every sample a wall-clock interval, so samples can be filtered by window.

Power: package power (RAPL PKG energy meter), effective CPU clock, thermal-zone
temperature and the % passive limit are logged once a second by a background
job. A phase counts as steady only if power and throughput drift less than
$DriftLimitPct over its kept window. The iGPU clock is not exposed as a
Windows counter; use HWiNFO64 alongside if you need it.

Usage:
  powershell -ExecutionPolicy Bypass -File step1-steady-state.ps1
  ... -Warmup 90 -Measure 60 -P 512 -Ub 512 -SkipCpuFull -Force
#>
param(
    [string]$GpuBin   = 'C:\Users\buzzv\igpu-lab\bin-vulkan',
    [string]$CpuBin   = 'C:\Users\buzzv\igpu-lab\bin-cpu',
    [string]$Model    = 'C:\Users\buzzv\igpu-lab\models\qwen2.5-1.5b-instruct-q4_k_m.gguf',
    [string]$Dev      = 'Vulkan0',
    [int]$P           = 512,
    [int]$Ub          = 512,
    [int]$Fa          = 1,
    [int]$CpuThreads  = 0,      # 0 = physical cores - 1 (leave one core for the Vulkan submit thread)
    [int]$GpuThreads  = 1,      # CPU threads of the iGPU process (all layers are offloaded)
    [int]$Warmup      = 90,
    [int]$Measure     = 60,
    [int]$MinReps     = 30,
    [double]$DriftLimitPct = 5,
    [switch]$SkipCpuFull,
    [switch]$Force,
    [string]$OutRoot  = (Join-Path (Split-Path $PSScriptRoot -Parent) 'results')
)
$ErrorActionPreference = 'Continue'   # PS 5.1 turns native stderr into errors under 'Stop'
Set-StrictMode -Version 2

$physical = (Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum
if ($CpuThreads -le 0) { $CpuThreads = [math]::Max(1, $physical - 1) }
$runDir = Join-Path $OutRoot ("step1-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $runDir | Out-Null
function Write-Log([string]$m) { $line = "[{0:HH:mm:ss}] {1}" -f (Get-Date), $m; Write-Host $line; Add-Content (Join-Path $runDir 'run.log') $line }

# ---------------------------------------------------------------- stats helpers
function Get-Median([double[]]$v) { if (-not $v -or $v.Count -eq 0) { return [double]::NaN }; $s = $v | Sort-Object; $n = $s.Count; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
function Get-Mean([double[]]$v)   { if (-not $v -or $v.Count -eq 0) { return [double]::NaN }; ($v | Measure-Object -Average).Average }
function Get-Pct([double[]]$v, [double]$q) { if (-not $v -or $v.Count -eq 0) { return [double]::NaN }; $s = @($v | Sort-Object); $s[[int][math]::Min($s.Count - 1, [math]::Floor($q * ($s.Count - 1) + 0.5))] }
# Linear trend over the window, as % of the mean: slope * window length / mean.
function Get-DriftPct([double[]]$t, [double[]]$y) {
    $n = $y.Count; if ($n -lt 3) { return [double]::NaN }
    $mt = Get-Mean $t; $my = Get-Mean $y; $num = 0.0; $den = 0.0
    for ($i = 0; $i -lt $n; $i++) { $num += ($t[$i] - $mt) * ($y[$i] - $my); $den += ($t[$i] - $mt) * ($t[$i] - $mt) }
    if ($den -eq 0 -or $my -eq 0) { return [double]::NaN }
    100.0 * ($num / $den) * (($t | Measure-Object -Maximum).Maximum - ($t | Measure-Object -Minimum).Minimum) / $my
}

# ---------------------------------------------------------------- pre-flight
Write-Log "run dir: $runDir"
$cpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$scheme  = (powercfg /getactivescheme) -join ' '
$batt    = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
$onAC    = (-not $batt) -or ($batt.BatteryStatus -eq 2) -or ($batt.BatteryStatus -ge 6)
$freeMB  = [math]::Round((Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue)   # free + standby
$bgLoad  = [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples | Measure-Object CookedValue -Average).Average, 1)
Write-Log "cpu: $cpuName, $physical physical cores; CPU side -t $CpuThreads, iGPU side -t $GpuThreads"
Write-Log "power scheme: $scheme"
Write-Log "on AC: $onAC; available RAM: $freeMB MB; background CPU load: $bgLoad %"
$problems = @()
if (-not $onAC)    { $problems += 'running on battery (power limits differ from AC)' }
if ($bgLoad -gt 10) { $problems += "background CPU load is $bgLoad % (want < 10 %)" }
if ($freeMB -lt 1200) { $problems += "only $freeMB MB RAM available (two model copies need ~2.2 GB)" }
foreach ($pr in $problems) { Write-Log "WARNING: $pr" }
if ($problems.Count -and -not $Force) { Write-Log 'aborting; fix the above or pass -Force'; exit 2 }

$devList = & (Join-Path $GpuBin 'llama-bench.exe') --list-devices 2>&1 | Out-String
$devLine = ($devList -split "`n" | Where-Object { $_ -match "^\s*$Dev\s*:" } | Select-Object -First 1)
Write-Log "device: $($devLine.Trim())"
if ($devLine -notmatch 'AMD Radeon\(TM\) Graphics') { Write-Log "WARNING: $Dev does not look like the integrated GPU" }

# ---------------------------------------------------------------- power / clock logger
$powerCsv = Join-Path $runDir 'power.csv'
$counters = @(
    '\Energy Meter(RAPL_Package0_PKG)\Power',
    '\Processor Information(_Total)\% Processor Performance',
    '\Processor Information(_Total)\Processor Frequency',
    '\Processor(_Total)\% Processor Time',
    '\Thermal Zone Information(*)\High Precision Temperature',
    '\Thermal Zone Information(*)\% Passive Limit'
)
$logger = Start-Job -ArgumentList $powerCsv, $counters -ScriptBlock {
    param($out, $counters)
    'utc,pkg_w,cpu_clock_mhz,cpu_busy_pct,temp_c,passive_limit_pct' | Set-Content $out
    Get-Counter -Counter $counters -SampleInterval 1 -Continuous -ErrorAction SilentlyContinue | ForEach-Object {
        $v = @{}; foreach ($s in $_.CounterSamples) { $v[$s.Path] = $s.CookedValue }
        $get = { param($pat) ($v.Keys | Where-Object { $_ -like $pat } | ForEach-Object { $v[$_] } | Select-Object -First 1) }
        $pkg  = (& $get '*rapl_package0_pkg)\power') / 1000.0          # mW -> W
        $clk  = (& $get '*processor frequency') * (& $get '*% processor performance') / 100.0
        $busy = (& $get '*processor(_total)\% processor time')
        $tmp  = (& $get '*high precision temperature') / 10.0 - 273.15 # tenths of K -> C
        $pl   = (& $get '*% passive limit')
        ('{0:o},{1:F2},{2:F0},{3:F1},{4:F1},{5:F0}' -f $_.Timestamp.ToUniversalTime(), $pkg, $clk, $busy, $tmp, $pl) | Add-Content $out
    }
}
Write-Log "power logger started (job $($logger.Id))"

# ---------------------------------------------------------------- bench runner
# A "runner" wraps one llama-bench process: stdout (JSON) and stderr go to files;
# stderr is tailed so each "prompt run k/R" line gets a timestamp.
function Start-Runner([string]$name, [string]$bin, [string[]]$benchArgs) {
    $so = Join-Path $runDir "$name.json"; $se = Join-Path $runDir "$name.stderr.txt"
    $argLine = ($benchArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    Add-Content (Join-Path $runDir 'commands.txt') "$name : $bin\llama-bench.exe $argLine"
    $proc = Start-Process -FilePath (Join-Path $bin 'llama-bench.exe') -ArgumentList $argLine -WorkingDirectory $bin `
        -RedirectStandardOutput $so -RedirectStandardError $se -NoNewWindow -PassThru
    $null = $proc.Handle   # keep the handle so ExitTime/ExitCode stay readable
    [pscustomobject]@{ Name = $name; Proc = $proc; StartUtc = [DateTime]::UtcNow; Json = $so; Err = $se; Pos = 0L; Buf = ''; Reps = @{}; WarmupUtc = $null; ExitUtc = $null }
}
function Update-Runner($r) {
    if (-not (Test-Path $r.Err)) { return }
    $now = [DateTime]::UtcNow
    $fs = [System.IO.File]::Open($r.Err, 'Open', 'Read', 'ReadWrite, Delete')
    try {
        if ($fs.Length -gt $r.Pos) {
            $fs.Position = $r.Pos; $bytes = New-Object byte[] ($fs.Length - $r.Pos); $n = $fs.Read($bytes, 0, $bytes.Length); $r.Pos += $n
            $r.Buf += [System.Text.Encoding]::UTF8.GetString($bytes, 0, $n)
            $lines = @($r.Buf -split "`n"); $r.Buf = $lines[-1]
            if ($lines.Count -lt 2) { return }
            foreach ($l in $lines[0..($lines.Count - 2)]) {
                if ($l -match 'warmup (prompt|generation) run') { $r.WarmupUtc = $now }
                elseif ($l -match '(prompt|gen\w*) run (\d+)/(\d+)') { $r.Reps[[int]$Matches[2]] = $now }
            }
        }
    } finally { $fs.Close() }
    if ($r.Proc.HasExited -and -not $r.ExitUtc) { $r.ExitUtc = $r.Proc.ExitTime.ToUniversalTime() }
}
function Wait-Runners($runners, [scriptblock]$onTick = $null) {
    while ($true) {
        foreach ($r in $runners) { Update-Runner $r }
        if ($onTick) { & $onTick }
        if (-not ($runners | Where-Object { -not $_.Proc.HasExited })) { break }
        Start-Sleep -Milliseconds 50
    }
    foreach ($r in $runners) { Update-Runner $r }
}
# Turn a finished runner into samples with wall-clock intervals.
function Get-RunnerSamples($r) {
    if ($r.Proc.ExitCode -ne 0) { Write-Log "WARNING: $($r.Name) exited with code $($r.Proc.ExitCode); see $($r.Err)" }
    $txt = Get-Content $r.Json -Raw
    if (-not $txt) { throw "$($r.Name): no JSON output" }
    $j = @($txt | ConvertFrom-Json)[0]
    $ns = @($j.samples_ns); $nRep = $ns.Count; $out = @()
    # Fallback when a progress line was missed: walk backward from process exit.
    $backEnd = @{}; $t = $r.ExitUtc
    for ($k = $nRep; $k -ge 1; $k--) { $backEnd[$k] = $t; $t = $t.AddTicks(- [long]($ns[$k - 1] / 100)) }
    for ($k = 1; $k -le $nRep; $k++) {
        $dur = [double]$ns[$k - 1] / 1e9
        if ($r.Reps.ContainsKey($k)) { $s = $r.Reps[$k]; $src = 'progress' } else { $s = $backEnd[$k].AddSeconds(-$dur); $src = 'backward' }
        $out += [pscustomobject]@{ run = $r.Name; rep = $k; start = $s; end = $s.AddSeconds($dur); dur_s = $dur; tps = $j.n_prompt / $dur; src = $src }
    }
    $out
}

$commonArgs = @('-m', $Model, '-p', "$P", '-n', '0', '-ub', "$Ub", '-fa', "$Fa", '-o', 'json', '--progress')
function Get-GpuArgs([int]$reps) { @('-dev', $Dev, '-ngl', '99', '-t', "$GpuThreads", '-r', "$reps") + $commonArgs }
function Get-CpuArgs([int]$reps, [int]$threads) { @('-t', "$threads", '-r', "$reps") + $commonArgs }

# Summarize one device's samples inside [ws, we] plus the power samples in that window.
function Get-WindowStats([string]$phase, [string]$device, $samples, [DateTime]$ws, [DateTime]$we) {
    $k = @($samples | Where-Object { $_.start -ge $ws -and $_.end -le $we })
    $pw = @(Import-Csv $powerCsv | ForEach-Object { [pscustomobject]@{ t = [DateTime]::Parse($_.utc).ToUniversalTime(); w = [double]$_.pkg_w; clk = [double]$_.cpu_clock_mhz; temp = [double]$_.temp_c; pl = [double]$_.passive_limit_pct } } |
        Where-Object { $_.t -ge $ws -and $_.t -le $we })
    $tps = [double[]]@($k | ForEach-Object { $_.tps })
    $tt  = [double[]]@($k | ForEach-Object { ($_.start - $ws).TotalSeconds })
    $pt  = [double[]]@($pw | ForEach-Object { ($_.t - $ws).TotalSeconds })
    $pv  = [double[]]@($pw | ForEach-Object { $_.w })
    $tpsDrift = Get-DriftPct $tt $tps; $pwDrift = Get-DriftPct $pt $pv
    $steady = ($k.Count -ge 8) -and ($pw.Count -ge 10) -and ([math]::Abs($tpsDrift) -le $DriftLimitPct) -and ([math]::Abs($pwDrift) -le $DriftLimitPct)
    [pscustomobject]@{
        phase = $phase; device = $device; n = $k.Count; window_s = [math]::Round(($we - $ws).TotalSeconds, 1)
        tps_median = [math]::Round((Get-Median $tps), 2); tps_p10 = [math]::Round((Get-Pct $tps 0.1), 2); tps_p90 = [math]::Round((Get-Pct $tps 0.9), 2)
        tps_drift_pct = [math]::Round($tpsDrift, 1)
        pkg_w = [math]::Round((Get-Mean $pv), 2); pkg_w_drift_pct = [math]::Round($pwDrift, 1)
        cpu_clock_mhz = [math]::Round((Get-Mean ([double[]]@($pw | ForEach-Object { $_.clk }))), 0)
        temp_c = [math]::Round((Get-Mean ([double[]]@($pw | ForEach-Object { $_.temp }))), 1)
        passive_limit_min = $(if ($pw.Count) { ($pw | Measure-Object pl -Minimum).Minimum } else { [double]::NaN })
        steady = $steady
    }
}

$allSamples = @(); $stats = @(); $failed = $false
try {
    # ------------------------------------------------------------ calibrate
    Write-Log 'calibrate: -r 3 per device'
    $cg = Start-Runner 'cal_igpu' $GpuBin (Get-GpuArgs 3); Wait-Runners @($cg)
    $cc = Start-Runner 'cal_cpu'  $CpuBin (Get-CpuArgs 3 $CpuThreads); Wait-Runners @($cc)
    $tg = Get-Median ([double[]]@(Get-RunnerSamples $cg | ForEach-Object { $_.dur_s }))
    $tc = Get-Median ([double[]]@(Get-RunnerSamples $cc | ForEach-Object { $_.dur_s }))
    Write-Log ("calibration: iGPU {0:N2} s/rep ({1:N1} t/s), CPU -t {2} {3:N2} s/rep ({4:N1} t/s)" -f $tg, ($P / $tg), $CpuThreads, $tc, ($P / $tc))

    # ------------------------------------------------------------ solo phases
    $solo = @(@{ name = 'igpu_solo'; dev = 'igpu'; bin = $GpuBin; t = $tg; args = { param($n) Get-GpuArgs $n } },
              @{ name = 'cpu_solo';  dev = "cpu_t$CpuThreads"; bin = $CpuBin; t = $tc; args = { param($n) Get-CpuArgs $n $CpuThreads } })
    if (-not $SkipCpuFull) { $solo += @{ name = 'cpu_solo_full'; dev = "cpu_t$physical"; bin = $CpuBin; t = $tc * $CpuThreads / $physical; args = { param($n) Get-CpuArgs $n $physical } } }
    foreach ($ph in $solo) {
        $reps = [math]::Max($MinReps, [int][math]::Ceiling(($Warmup + $Measure) / $ph.t) + 2)
        Write-Log "$($ph.name): -r $reps (~$([int]($reps * $ph.t)) s; warm-up $Warmup s, then measure)"
        $r = Start-Runner $ph.name $ph.bin (& $ph.args $reps); Wait-Runners @($r)
        $s = @(Get-RunnerSamples $r); $allSamples += $s
        $ws = $s[0].start.AddSeconds($Warmup); $we = $s[-1].end
        if (($we - $ws).TotalSeconds -lt $Measure * 0.5) { Write-Log "WARNING: $($ph.name) measured window is only $([int]($we - $ws).TotalSeconds) s" }
        $st = Get-WindowStats $ph.name $ph.dev $s $ws $we; $stats += $st
        Write-Log ("  {0}: {1:N1} t/s median over {2} reps, {3:N1} W, steady={4}" -f $ph.name, $st.tps_median, $st.n, $st.pkg_w, $st.steady)
    }

    # ------------------------------------------------------------ concurrent phase
    # iGPU warms up alone, then the CPU joins. Planned overlap: 2 x Measure; keep its second half.
    $overlap = 2 * $Measure
    $repsC = [math]::Max($MinReps, [int][math]::Ceiling($overlap / $tc))
    $repsG = [math]::Max($MinReps, [int][math]::Ceiling(($Warmup + 1.3 * $overlap) / $tg) + 2)
    Write-Log "concurrent: iGPU -r $repsG starts now; CPU -t $CpuThreads -r $repsC joins after $Warmup s of iGPU repetitions"
    $rg = Start-Runner 'conc_igpu' $GpuBin (Get-GpuArgs $repsG)
    $script:rc = $null
    Wait-Runners @($rg) {
        if ($script:rc) { Update-Runner $script:rc }
        if (-not $script:rc -and $rg.Reps.ContainsKey(1) -and ([DateTime]::UtcNow - $rg.Reps[1]).TotalSeconds -ge $Warmup) {
            $script:rc = Start-Runner 'conc_cpu' $CpuBin (Get-CpuArgs $repsC $CpuThreads)
            Write-Log '  CPU process started'
        }
    }
    if (-not $script:rc) { throw 'iGPU run finished before the warm-up ended; raise -MinReps or check the calibration' }
    Wait-Runners @($script:rc)
    $sg = @(Get-RunnerSamples $rg); $sc = @(Get-RunnerSamples $script:rc); $allSamples += $sg + $sc
    # Overlap = both processes inside their timed repetitions.
    $os = @($sg[0].start, $sc[0].start) | Sort-Object | Select-Object -Last 1
    $oe = @($sg[-1].end, $sc[-1].end) | Sort-Object | Select-Object -First 1
    $ov = ($oe - $os).TotalSeconds
    Write-Log ("  overlap {0:N0} s (planned {1} s); keeping the second half" -f $ov, $overlap)
    if ($ov -lt $overlap * 0.6) { Write-Log 'WARNING: overlap much shorter than planned; results have few samples' }
    $ks = $os.AddSeconds($ov / 2)
    $stats += Get-WindowStats 'concurrent' 'igpu' $sg $ks $oe
    $stats += Get-WindowStats 'concurrent' "cpu_t$CpuThreads" $sc $ks $oe
}
catch {
    Write-Log "FAILED: $($_.Exception.Message) (line $($_.InvocationInfo.ScriptLineNumber))"
    $failed = $true
}
finally {
    Stop-Job $logger -ErrorAction SilentlyContinue; Remove-Job $logger -Force -ErrorAction SilentlyContinue
    if ($allSamples.Count) {
        $allSamples | Select-Object run, rep, @{n = 'start_utc'; e = { $_.start.ToString('o') } }, @{n = 'end_utc'; e = { $_.end.ToString('o') } }, dur_s, tps, src |
            Export-Csv -NoTypeInformation (Join-Path $runDir 'samples.csv')
    }
}

# ---------------------------------------------------------------- report
if ($failed) { exit 1 }
$stats | Export-Csv -NoTypeInformation (Join-Path $runDir 'phases.csv')
function Get-Stat($phase, $device) { $stats | Where-Object { $_.phase -eq $phase -and $_.device -eq $device } | Select-Object -First 1 }
$gS = Get-Stat 'igpu_solo' 'igpu'; $cS = Get-Stat 'cpu_solo' "cpu_t$CpuThreads"; $fS = Get-Stat 'cpu_solo_full' "cpu_t$physical"
$gC = Get-Stat 'concurrent' 'igpu'; $cC = Get-Stat 'concurrent' "cpu_t$CpuThreads"
$bestSolo = @($gS.tps_median, $cS.tps_median) + $(if ($fS) { @($fS.tps_median) } else { @() }) | Measure-Object -Maximum | Select-Object -ExpandProperty Maximum
$sum = $gC.tps_median + $cC.tps_median
$ideal = $gS.tps_median + $cS.tps_median
$fmtRow = { param($s) "| {0} | {1} | {2} | {3:N1} | {4:N1}-{5:N1} | {6:+0.0;-0.0} | {7:N1} | {8:+0.0;-0.0} | {9:N0} | {10:N1} | {11} | {12} |" -f $s.phase, $s.device, $s.n, $s.tps_median, $s.tps_p10, $s.tps_p90, $s.tps_drift_pct, $s.pkg_w, $s.pkg_w_drift_pct, $s.cpu_clock_mhz, $s.temp_c, $s.passive_limit_min, $(if ($s.steady) { 'yes' } else { '**NO**' }) }
$md = @()
$md += "# Step 1: steady-state CPU + iGPU prefill - $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
$md += ''
$md += "Model ``$(Split-Path $Model -Leaf)``, pp$P, -ub $Ub, -fa $Fa. iGPU ``$Dev`` (-t $GpuThreads), CPU side -t $CpuThreads (of $physical physical cores)."
$md += "Warm-up $Warmup s, measure $Measure s; concurrent overlap planned $(2 * $Measure) s, second half kept. Pre-flight: AC=$onAC, background load $bgLoad %, available RAM $freeMB MB."
$md += ''
$md += '| phase | device | n | t/s median | p10-p90 | t/s drift % | pkg W | W drift % | CPU MHz | temp C | passive limit min % | steady |'
$md += '|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|'
foreach ($s in $stats) { $md += & $fmtRow $s }
$md += ''
$md += '## Result'
$md += ''
$md += ("- iGPU kept {0:P0} of its solo speed while the CPU ran; CPU kept {1:P0}." -f ($gC.tps_median / $gS.tps_median), ($cC.tps_median / $cS.tps_median))
$md += ("- Combined concurrent: **{0:N1} t/s** vs best single device {1:N1} t/s -> **combined ratio {2:N3}**." -f $sum, $bestSolo, ($sum / $bestSolo))
$md += ("- Ideal (no interference) would be {0:N1} t/s; concurrency kept {1:P0} of it." -f $ideal, ($sum / $ideal))
$allSteady = -not ($stats | Where-Object { -not $_.steady })
if (-not $allSteady) { $md += '- **At least one window was not steady** (drift above the limit or too few samples). Treat the ratio as unconfirmed; rerun with a longer -Warmup/-Measure.' }
$md += '- This is an upper bound for a split: two independent processes never wait at a barrier. Step 2 measures what a real split loses to synchronization.'
$md | Set-Content -Encoding utf8 (Join-Path $runDir 'summary.md')
$md | ForEach-Object { Write-Host $_ }
Write-Log "saved: $runDir"
