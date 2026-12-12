# Step 5: sweep the scalar flash-attention tile on the iGPU with tools\bin\fa_tune.exe.
# Screen: every valid tile once at n_kv=2048 (one 512-token ubatch at the end of a 2048-token prompt).
# Confirm: the best -Top tiles plus the default, rotated over -Rounds rounds, on the full pp4096 range (n_kv 512..4096).
# Tiles go in through GGML_VK_FA_SCALAR_HS<hs>="block_rows,block_cols,row_split,workgroup_size,d_split,shmem_staging,limit_occupancy_shmem".
# Other models: -Hs/-Heads/-KvHeads/-Layers (defaults: Qwen2.5-1.5B). -DSplits 4,8,16 and -MaxOf 512 reproduce the first hs128 sweep.
param(
    [string]$Backends = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [int]$Top = 8,
    [int]$Rounds = 2,
    [int]$Hs = 128,
    [int]$Heads = 12,
    [int]$KvHeads = 2,
    [int]$Layers = 28,
    [int[]]$DSplits = @(4, 8, 16),
    [int]$MaxOf = 512,   # cap on O accumulator floats per thread: rows_per_thread * Hs / d_split
    [string]$Tag = '',
    [string]$Opt = '',   # GGML_VK_FA_OPT shader options for every run except the 'stock' reference (default tile, no options)
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$exe = Join-Path $PSScriptRoot '..\tools\bin\fa_tune.exe'
if (-not (Test-Path $exe)) { Write-Host 'missing tools\bin\fa_tune.exe; run tools\build.cmd'; exit 2 }
$env:PATH = "$Backends;$env:PATH"
$envName = "GGML_VK_FA_SCALAR_HS$Hs"
Remove-Item Env:GGML_VK_FA_SCALAR -ErrorAction SilentlyContinue
Remove-Item "Env:$envName" -ErrorAction SilentlyContinue
$shape = @('--hs', "$Hs", '--heads', "$Heads", '--kv-heads', "$KvHeads", '--layers', "$Layers")
$out = Join-Path $OutRoot ("step5fa-" + $(if ($Tag) { "$Tag-" } else { '' }) + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Fa([string]$tile, [string[]]$extra) {
    if ($Opt -and $tile -ne 'stock') { $env:GGML_VK_FA_OPT = $Opt } else { Remove-Item Env:GGML_VK_FA_OPT -ErrorAction SilentlyContinue }
    if ($tile -eq 'default' -or $tile -eq 'stock') { Remove-Item "Env:$envName" -ErrorAction SilentlyContinue } else { Set-Item "Env:$envName" $tile }
    $txt = & $exe --dir $Backends @shape @extra 2>&1 | Out-String
    Remove-Item "Env:$envName", Env:GGML_VK_FA_OPT -ErrorAction SilentlyContinue
    "### $tile $($extra -join ' ')`n$txt" | Out-File -Append -Encoding ascii (Join-Path $out 'raw.log')
    return $txt
}

# valid tiles: Hs split over d_split lanes in vec4s; cols_per_iter = wg / d_split / row_split must divide Bc
$tiles = @('default')
foreach ($wg in 64, 128, 256) { foreach ($ds in $DSplits) { foreach ($rs in 1, 2, 4, 8) {
    if ($ds * $rs -gt $wg) { continue }
    if (($Hs / 4) % $ds -ne 0) { continue }
    $cpi = $wg / $ds / $rs
    foreach ($br in 8, 16, 32, 64) { foreach ($bc in 16, 32, 64, 128) { foreach ($st in 0, 1) {
        if ($br % $rs -ne 0) { continue }
        if (($br / $rs) -gt 16) { continue }            # rows per thread: register pressure
        if ($bc % $cpi -ne 0 -or ($bc / $cpi) -gt 16) { continue }
        if (($br / $rs) * ($bc / $cpi) -gt 64) { continue }  # S tile per thread
        if (($br / $rs) * $Hs / $ds -gt $MaxOf) { continue }  # O accumulators per thread
        $tiles += "$br,$bc,$rs,$wg,$ds,$st,0"
    } } }
} } }
Write-Host "hs $Hs heads $Heads/$KvHeads layers ${Layers}: screening $($tiles.Count) tiles at n_kv=2048"

$screen = @()
foreach ($t in $tiles) {
    $txt = Invoke-Fa $t @('--kv', '2048', '--reps', '3', '--check-rows', '6')
    $m = [regex]::Match($txt, 'RESULT n_kv=2048\s+ub=512\s+med\s+([\d.]+) ms.*rel_rms ([\d.e+-]+)')
    # a tile that does not fit in shared memory silently runs the default: count it as failed
    if (-not $m.Success -or $txt -match 'does not fit') { $screen += [pscustomobject]@{ tile = $t; ms = [double]::NaN; rel = [double]::NaN }; continue }
    $screen += [pscustomobject]@{ tile = $t; ms = [double]$m.Groups[1].Value; rel = [double]$m.Groups[2].Value }
}
$screen | Export-Csv -NoTypeInformation (Join-Path $out 'screen.csv')
$base = ($screen | Where-Object tile -eq 'default').ms
$good = $screen | Where-Object { -not [double]::IsNaN($_.ms) -and $_.rel -lt 1e-2 } | Sort-Object ms
$bad = $screen | Where-Object { [double]::IsNaN($_.ms) -or $_.rel -ge 1e-2 }
Write-Host ("default {0:N1} ms; best {1} {2:N1} ms; {3} tiles failed or wrong" -f $base, $good[0].tile, $good[0].ms, @($bad).Count)

$finalists = $(if ($Opt) { @('stock', 'default') } else { @('default') }) + @($good | Where-Object tile -ne 'default' | Select-Object -First $Top | ForEach-Object tile)
$rows = @()
for ($r = 1; $r -le $Rounds; $r++) {
    $order = if ($r % 2) { $finalists } else { $finalists[($finalists.Count - 1)..0] }
    foreach ($t in $order) {
        $txt = Invoke-Fa $t @('--reps', '5')
        $g = { param($k) $x = [regex]::Match($txt, "TOTAL $k ([\d.]+)"); if ($x.Success) { [double]$x.Groups[1].Value } else { [double]::NaN } }
        $w = [regex]::Match($txt, 'WORST rel_rms ([\d.e+-]+)')
        $rows += [pscustomobject]@{ round = $r; tile = $t; pp512 = (& $g 'fa_ms_pp512'); pp2048 = (& $g 'fa_ms_pp2048'); pp4096 = (& $g 'fa_ms_pp4096'); rel = $(if ($w.Success) { [double]$w.Groups[1].Value } else { [double]::NaN }) }
        Write-Host "round $r $t done"
    }
}
$rows | Export-Csv -NoTypeInformation (Join-Path $out 'confirm.csv')

$ref = if ($Opt) { 'stock' } else { 'default' }
$med = { param($v) $s = @($v | Sort-Object); $s[[int][math]::Floor(($s.Count - 1) / 2)] }
$md = @('# Step 5 flash-attention tile sweep', '', "shape: hs $Hs, heads $Heads, kv heads $KvHeads, $Layers layers; shader options GGML_VK_FA_OPT=$(if ($Opt) { $Opt } else { 'none' }) ('stock' = default tile without options)", '', "screen: $($tiles.Count) tiles at n_kv=2048, $(@($bad).Count) failed or rel_rms >= 1e-2", '',
        'confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds', '',
        "| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs $ref pp4096 | worst rel_rms |", '|---|--:|--:|--:|--:|--:|')
$b4 = & $med ($rows | Where-Object tile -eq $ref | ForEach-Object pp4096)
foreach ($t in $finalists) {
    $x = $rows | Where-Object tile -eq $t
    $p4 = & $med ($x | ForEach-Object pp4096)
    $md += ('| {0} | {1:N0} | {2:N0} | {3:N0} | {4:N2}x | {5:0.00e+0} |' -f $t, (& $med ($x | ForEach-Object pp512)), (& $med ($x | ForEach-Object pp2048)), $p4, ($b4 / $p4), (($x | Measure-Object rel -Maximum).Maximum))
}
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"
