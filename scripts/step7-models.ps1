# Step 7: real-model check of the Step 4-6 knobs on models with other head sizes (Llama-3.2-1B hs64, Gemma-2-2B hs256).
# Sides (same patched ggml-vulkan.dll, only env vars change):
#   stock = no knobs
#   cap   = only GGML_VK_FA_SCALAR_HS<Hs>=<Cap> (block_rows cap, the proposed upstream fix); run only when -Cap is given
#   tuned = Step 4 matmul tiles + GGML_VK_FA_SCALAR_HS<Hs>=<FaTile> + GGML_VK_FA_OPT=<FaOpt>
# Part 1: llama-bench prefill/decode, sides rotate each round, medians. Part 2: llama-perplexity per side (skip with -NoPpl).
# Output: results\step7-<Tag>-<time>\runs.csv, summary.md, ppl logs.
param(
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [int]$Hs,
    [Parameter(Mandatory)] [string]$FaTile,
    [string]$Cap = '',
    [string]$Tag = "hs$Hs",
    [string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [string]$Src = 'C:\Users\buzzv\igpu-lab\llama.cpp',
    [string]$Dev = 'Vulkan0',
    [string]$TileM = '256,64,64,32,16,16,2,2,2,1,16',
    [string]$TileL = '256,128,128,32,64,64,2,4,4,1,64',
    [string]$LMinK = '8192',
    [string]$FaOpt = '19',
    [string]$Prompts = '512,1024,2048,4096',
    [int]$Gen = 64,
    [int]$Rounds = 3,
    [int]$Reps = 2,
    [int]$MinFreeMB = 900,
    [switch]$NoPpl,
    [int]$Ctx = 2048,
    [int]$Chunks = 20,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$hsKnob = "GGML_VK_FA_SCALAR_HS$Hs"
$knobs = 'GGML_VK_WT_M', 'GGML_VK_WT_L', 'GGML_VK_WT_L_MIN_K', 'GGML_VK_FA_SCALAR', 'GGML_VK_FA_OPT', $hsKnob
function Clear-Knobs { foreach ($k in $knobs) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
function Set-Side($side) {
    Clear-Knobs
    if ($side -eq 'cap') { Set-Item "Env:$hsKnob" $Cap }
    if ($side -eq 'tuned') {
        $env:GGML_VK_WT_M = $TileM; $env:GGML_VK_WT_L = $TileL; $env:GGML_VK_WT_L_MIN_K = $LMinK
        Set-Item "Env:$hsKnob" $FaTile; $env:GGML_VK_FA_OPT = $FaOpt
    }
}
function Get-Free { [int](Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue }
function Get-Load { [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 2).CounterSamples | Measure-Object CookedValue -Average).Average, 1) }
function Get-Median($v) { $s = @($v | Sort-Object); $n = $s.Count; if (-not $n) { return $null }; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }

Clear-Knobs
$out = Join-Path $OutRoot ("step7-$Tag-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$sides = @('stock') + $(if ($Cap) { @('cap') } else { @() }) + @('tuned')
$ns = $sides.Count
$rows = New-Object System.Collections.Generic.List[object]

for ($r = 1; $r -le $Rounds; $r++) {
    $k = ($r - 1) % $ns
    $order = @($sides[$k..($ns - 1)]) + $(if ($k -gt 0) { @($sides[0..($k - 1)]) } else { @() })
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

$md = @("# Step 7 $Tag end-to-end: $(Split-Path $Model -Leaf) ($Rounds rounds x $Reps reps, medians, -ub 512 -fa 1)", '')
$hdr = '| test | ' + (($sides | ForEach-Object { "$_ t/s" }) -join ' | ') + ' | ' + (($sides | Where-Object { $_ -ne 'stock' } | ForEach-Object { "$_ vs stock" }) -join ' | ') + ' | ' + (($sides | ForEach-Object { "TTFT $_ s" }) -join ' | ') + ' |'
$md += $hdr, ('|---' + ('|--:' * ($ns * 3 - 1)) + '|')
foreach ($test in ($rows.test | Select-Object -Unique)) {
    $v = @{}; foreach ($s in $sides) { $v[$s] = Get-Median ($rows | Where-Object { $_.side -eq $s -and $_.test -eq $test }).tps }
    $cells = @($sides | ForEach-Object { '{0:N1}' -f $v[$_] })
    $cells += @($sides | Where-Object { $_ -ne 'stock' } | ForEach-Object { if ($v.stock) { '{0:N2}x' -f ($v[$_] / $v.stock) } else { '' } })
    $cells += @($sides | ForEach-Object { if ($test -like 'pp*' -and $v[$_]) { '{0:N2}' -f ([int]$test.Substring(2) / $v[$_]) } else { '' } })
    $md += "| $test | " + ($cells -join ' | ') + ' |'
}
$md += '', $(if ($Cap) { "cap: $hsKnob=$Cap only" } else { '' }), "tuned: GGML_VK_WT_M=$TileM, GGML_VK_WT_L=$TileL, GGML_VK_WT_L_MIN_K=$LMinK, $hsKnob=$FaTile, GGML_VK_FA_OPT=$FaOpt", 'bg load / free RAM per run: see runs.csv'

if (-not $NoPpl) {
    $text = Join-Path $out 'docs.txt'
    $files = @(Get-Item (Join-Path $Src 'README.md')) + @(Get-ChildItem (Join-Path $Src 'docs') -Recurse -Filter *.md | Sort-Object FullName)
    ($files | ForEach-Object { Get-Content $_.FullName -Raw }) -join "`n`n" | Out-File -Encoding utf8 $text
    $md += '', "## Perplexity (llama.cpp README + docs\*.md, -c $Ctx -b $Ctx -ub 512 --chunks $Chunks, iGPU)", '', '| side | perplexity | +/- | time |', '|---|--:|--:|--:|'
    foreach ($side in $sides) {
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
