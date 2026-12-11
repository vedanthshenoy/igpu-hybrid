# Step 5: sweep the scalar flash-attention tile on the iGPU with tools\bin\fa_tune.exe.
# Screen: every valid tile once at n_kv=2048 (one 512-token ubatch at the end of a 2048-token prompt).
# Confirm: the best -Top tiles plus the default, rotated over -Rounds rounds, on the full pp4096 range (n_kv 512..4096).
# Tiles go in through GGML_VK_FA_SCALAR="block_rows,block_cols,row_split,workgroup_size,d_split,shmem_staging,limit_occupancy_shmem".
param(
    [string]$Backends = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [int]$Top = 8,
    [int]$Rounds = 2,
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$exe = Join-Path $PSScriptRoot '..\tools\bin\fa_tune.exe'
if (-not (Test-Path $exe)) { Write-Host 'missing tools\bin\fa_tune.exe; run tools\build.cmd'; exit 2 }
$env:PATH = "$Backends;$env:PATH"
Remove-Item Env:GGML_VK_FA_SCALAR -ErrorAction SilentlyContinue
$out = Join-Path $OutRoot ("step5fa-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Fa([string]$tile, [string[]]$extra) {
    if ($tile -eq 'default') { Remove-Item Env:GGML_VK_FA_SCALAR -ErrorAction SilentlyContinue } else { $env:GGML_VK_FA_SCALAR = $tile }
    $txt = & $exe --dir $Backends @extra 2>&1 | Out-String
    Remove-Item Env:GGML_VK_FA_SCALAR -ErrorAction SilentlyContinue
    "### $tile $($extra -join ' ')`n$txt" | Out-File -Append -Encoding ascii (Join-Path $out 'raw.log')
    return $txt
}

# valid tiles: HSK=128 split over d_split lanes in vec4s; cols_per_iter = wg / d_split / row_split must divide Bc
$tiles = @('default')
foreach ($wg in 64, 128, 256) { foreach ($ds in 4, 8, 16) { foreach ($rs in 1, 2, 4, 8) {
    if ($ds * $rs -gt $wg) { continue }
    $cpi = $wg / $ds / $rs
    foreach ($br in 8, 16, 32, 64) { foreach ($bc in 16, 32, 64, 128) { foreach ($st in 0, 1) {
        if ($br % $rs -ne 0) { continue }
        if (($br / $rs) -gt 16) { continue }            # rows per thread: register pressure
        if ($bc % $cpi -ne 0 -or ($bc / $cpi) -gt 16) { continue }
        if (($br / $rs) * ($bc / $cpi) -gt 64) { continue }  # S tile per thread
        $tiles += "$br,$bc,$rs,$wg,$ds,$st,0"
    } } }
} } }
Write-Host "screening $($tiles.Count) tiles at n_kv=2048"

$screen = @()
foreach ($t in $tiles) {
    $txt = Invoke-Fa $t @('--kv', '2048', '--reps', '3', '--check-rows', '6')
    $m = [regex]::Match($txt, 'RESULT n_kv=2048\s+ub=512\s+med\s+([\d.]+) ms.*rel_rms ([\d.e+-]+)')
    if (-not $m.Success) { $screen += [pscustomobject]@{ tile = $t; ms = [double]::NaN; rel = [double]::NaN }; continue }
    $screen += [pscustomobject]@{ tile = $t; ms = [double]$m.Groups[1].Value; rel = [double]$m.Groups[2].Value }
}
$screen | Export-Csv -NoTypeInformation (Join-Path $out 'screen.csv')
$base = ($screen | Where-Object tile -eq 'default').ms
$good = $screen | Where-Object { -not [double]::IsNaN($_.ms) -and $_.rel -lt 1e-2 } | Sort-Object ms
$bad = $screen | Where-Object { [double]::IsNaN($_.ms) -or $_.rel -ge 1e-2 }
Write-Host ("default {0:N1} ms; best {1} {2:N1} ms; {3} tiles failed or wrong" -f $base, $good[0].tile, $good[0].ms, @($bad).Count)

$finalists = @('default') + @($good | Where-Object tile -ne 'default' | Select-Object -First $Top | ForEach-Object tile)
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

$med = { param($v) $s = @($v | Sort-Object); $s[[int][math]::Floor(($s.Count - 1) / 2)] }
$md = @('# Step 5 flash-attention tile sweep', '', "screen: $($tiles.Count) tiles at n_kv=2048, $(@($bad).Count) failed or rel_rms >= 1e-2", '',
        'confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds', '',
        '| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs default pp4096 | worst rel_rms |', '|---|--:|--:|--:|--:|--:|')
$b4 = & $med ($rows | Where-Object tile -eq 'default' | ForEach-Object pp4096)
foreach ($t in $finalists) {
    $x = $rows | Where-Object tile -eq $t
    $p4 = & $med ($x | ForEach-Object pp4096)
    $md += ('| {0} | {1:N0} | {2:N0} | {3:N0} | {4:N2}x | {5:0.00e+0} |' -f $t, (& $med ($x | ForEach-Object pp512)), (& $med ($x | ForEach-Object pp2048)), $p4, ($b4 / $p4), (($x | Measure-Object rel -Maximum).Maximum))
}
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"
