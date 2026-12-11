# Step 4: sweep Vulkan matmul tile shapes on the iGPU with tools\bin\mm_tune.exe.
# Each config is one process with GGML_VK_WT_M set (patched ggml-vulkan.dll in -Backends, see patches\).
# A config value 'M=...;L=...;LK=...' sets GGML_VK_WT_M, GGML_VK_WT_L and GGML_VK_WT_L_MIN_K instead (Set 'policy').
# Configs run in a rotated order every round, so slow drift (heat, background load) hits all of them alike.
# Output: results\step4-<time>\runs.csv (one row per config x round x shape) and summary.md.
param(
    [string]$Backends = 'C:\Users\buzzv\igpu-lab\bin-dev',
    [int]$Rounds = 3,
    [int]$Reps = 8,
    [int]$Nodes = 1,
    [string[]]$Only = @(),
    [string]$Set = 'screen',
    [string]$ShapeSet = 'qwen1.5b',
    [string]$OutRoot = (Join-Path $PSScriptRoot '..\results')
)
$ErrorActionPreference = 'Continue'
$exe = Join-Path $PSScriptRoot '..\tools\bin\mm_tune.exe'
if (-not (Test-Path $exe)) { Write-Host 'missing tools\bin\mm_tune.exe; run tools\build.cmd'; exit 2 }

# name = BLOCK_SIZE,BM,BN,BK,WM,WN,WMITER,TM,TN,TK,WARP ('' = llama.cpp default)
$configs = [ordered]@{
    'default_128x64x64'   = ''
    'radv_gcn_256x64x64'  = '256,64,64,32,16,16,2,2,2,1,16'
    'b128_128x64_t4x4'    = '128,128,64,32,64,64,2,4,4,1,64'
    'b128_128x64_t8x2'    = '128,128,64,32,64,64,2,8,2,1,64'
    'b128_128x32_t4x2'    = '128,128,32,32,64,32,2,4,2,1,64'
    'b128_256x32_t4x4'    = '128,256,32,32,128,32,2,4,4,1,64'
    'b256_128x64_t4x2'    = '256,128,64,32,64,32,2,4,2,1,64'
    'b256_128x64_w16'     = '256,128,64,32,32,16,2,2,2,1,16'
    'b256_128x64_i1'      = '256,128,64,32,64,32,1,4,2,1,64'
    'b256_128x128_t4x4'   = '256,128,128,32,64,64,2,4,4,1,64'
    'b256_256x64_t4x4'    = '256,256,64,32,128,32,2,4,4,1,64'
    'b64_64x32_t4x2'      = '64,64,32,32,64,32,2,4,2,1,64'
}
if ($Set -eq 'gcn') {
    # second screen: around the GCN tile that won the first screen (16 outputs per thread, logical warp 16)
    $configs = [ordered]@{
        'default_128x64x64'   = ''
        'radv_gcn_256x64x64'  = '256,64,64,32,16,16,2,2,2,1,16'
        'g128_64x32_w16'      = '128,64,32,32,16,16,2,2,2,1,16'
        'g128_32x64_w16'      = '128,32,64,32,16,16,2,2,2,1,16'
        'g256_64x64_i1'       = '256,64,64,32,16,16,1,2,2,1,16'
        'g256_64x64_t4x2'     = '256,64,64,32,16,16,1,4,2,1,16'
        'g256_64x64_t2x4'     = '256,64,64,32,16,16,2,2,4,1,16'
        'g256_64x64_w32'      = '256,64,64,32,32,16,2,2,2,1,32'
        'g256_64x64_w64'      = '256,64,64,32,32,32,2,2,2,1,64'
        'g256_64x128_w16'     = '256,64,128,32,16,32,2,2,2,1,16'
        'g512_64x128_w16'     = '512,64,128,32,16,16,2,2,2,1,16'
    }
}
$tall = [ordered]@{
    # taller tiles: fewer re-reads of the f32 activations, for the long-K ffn_down shape
    'radv_gcn_256x64x64'  = '256,64,64,32,16,16,2,2,2,1,16'
    'b256_128x64_t4x2'    = '256,128,64,32,64,32,2,4,2,1,64'
    'b256_128x64_w16'     = '256,128,64,32,32,16,2,2,2,1,16'
    'b256_128x128_t4x4'   = '256,128,128,32,64,64,2,4,4,1,64'
    'b256_256x64_t4x4'    = '256,256,64,32,128,32,2,4,4,1,64'
    'b512_128x128_w16'    = '512,128,128,32,32,16,2,2,2,1,16'
}
$gcnM = '256,64,64,32,16,16,2,2,2,1,16'; $bigL = '256,128,128,32,64,64,2,4,4,1,64'
if ($Set -eq 'policy') {
    $configs = [ordered]@{
        'default'            = ''
        'gcn_m'              = "M=$gcnM"
        'gcn_m+L_k4096'      = "M=$gcnM;L=$bigL;LK=4096"
        'gcn_m+L_k8192'      = "M=$gcnM;L=$bigL;LK=8192"
    }
}
if ($Set -eq 'tall') { $configs = [ordered]@{ 'default_128x64x64' = '' }; foreach ($k in $tall.Keys) { $configs[$k] = $tall[$k] } }
if ($Only.Count) { $keep = [ordered]@{}; foreach ($k in $configs.Keys) { if ($Only -contains $k) { $keep[$k] = $configs[$k] } }; $configs = $keep }

# reject configs the shader cannot run (thread mapping and shared-memory load strides)
function Test-Config([string]$v) {
    if (-not $v -or $v -like '*=*') { return $true }
    $a = $v.Split(',') | ForEach-Object { [int]$_ }
    $B, $BM, $BN, $BK, $WM, $WN, $WMI, $TM, $TN, $TK, $WARP = $a
    if ($B % $WARP) { return $false }
    if ((($BM / $WM) * ($BN / $WN)) -ne ($B / $WARP)) { return $false }
    $wni = ($WM * $WN) / ($WARP * $TM * $TN * $WMI)
    if ($wni -lt 1 -or $wni -ne [math]::Floor($wni)) { return $false }
    $wsm = $WM / $WMI; $wsn = $WN / $wni
    if ($wsm % $TM -or $wsn % $TN -or $TM % 2 -or $TN % 2) { return $false }
    if ((($wsm / $TM) * ($wsn / $TN)) -ne $WARP) { return $false }
    if ($BM % ($B / 8) -or $BN % ($B / 4)) { return $false }   # q4_K A loads (vec4), aligned f32 B loads (vec8)
    return $true
}
foreach ($k in @($configs.Keys)) { if (-not (Test-Config $configs[$k])) { Write-Host "skip invalid config $k"; $configs.Remove($k) } }

$out = Join-Path $OutRoot ("step4-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Force $out | Out-Null
$env:PATH = "$Backends;$env:PATH"
$rows = New-Object System.Collections.Generic.List[object]
$names = @($configs.Keys)
for ($r = 1; $r -le $Rounds; $r++) {
    $rot = ($r - 1) % $names.Count
    $order = $names[$rot..($names.Count - 1)] + $(if ($rot) { $names[0..($rot - 1)] } else { @() })
    foreach ($name in $order) {
        $load = [math]::Round(((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 1).CounterSamples.CookedValue), 1)
        $ram = [int](Get-Counter '\Memory\Available MBytes').CounterSamples.CookedValue
        Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K -ErrorAction SilentlyContinue
        $v = $configs[$name]
        if ($v -like '*=*') {
            foreach ($kv in $v.Split(';')) { $k, $x = $kv.Split('=', 2); switch ($k) { 'M' { $env:GGML_VK_WT_M = $x } 'L' { $env:GGML_VK_WT_L = $x } 'LK' { $env:GGML_VK_WT_L_MIN_K = $x } } }
        } elseif ($v) { $env:GGML_VK_WT_M = $v }
        $txt = & $exe --dir $Backends --reps $Reps --nodes $Nodes --set $ShapeSet 2>&1 | Out-String
        Remove-Item Env:GGML_VK_WT_M, Env:GGML_VK_WT_L, Env:GGML_VK_WT_L_MIN_K -ErrorAction SilentlyContinue
        $txt | Out-File -Append -Encoding ascii (Join-Path $out 'raw.log')
        $total = if ($txt -match 'TOTAL matmul_ms_per_ubatch ([\d.]+)') { [double]$Matches[1] } else { $null }
        foreach ($m in [regex]::Matches($txt, 'RESULT (\S+)\s+(\S+).*?med\s+([\d.]+) ms.*?([\d.]+) GFLOPS\s+rel_rms ([\d.e+-]+) rel_max ([\d.e+-]+)')) {
            $rows.Add([pscustomobject]@{ round = $r; config = $name; shape = $m.Groups[1].Value; type = $m.Groups[2].Value
                ms = [double]$m.Groups[3].Value; gflops = [double]$m.Groups[4].Value
                rel_rms = [double]$m.Groups[5].Value; rel_max = [double]$m.Groups[6].Value; total_ms = $total; bg_load = $load; avail_mb = $ram })
        }
        if ($null -eq $total) { Write-Host "round $r ${name}: FAILED"; $rows.Add([pscustomobject]@{ round = $r; config = $name; shape = 'FAILED'; total_ms = $null; bg_load = $load; avail_mb = $ram }) }
        else { Write-Host ("round {0} {1,-20} total {2,7:N1} ms  load {3}%  ram {4} MB" -f $r, $name, $total, $load, $ram) }
    }
}
$rows | Export-Csv -NoTypeInformation (Join-Path $out 'runs.csv')

function Get-Median($v) { $s = @($v | Sort-Object); $n = $s.Count; if (-not $n) { return $null }; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
$ok = $rows | Where-Object { $_.shape -ne 'FAILED' }
$shapes = @($ok | ForEach-Object shape | Select-Object -Unique)
$base = Get-Median (($ok | Where-Object { $_.config -eq $names[0] -and $_.shape -eq $shapes[0] }).total_ms)
$md = @("# Step 4 tile sweep, set $Set, shapes $ShapeSet ($Rounds rounds x $Reps reps, $Nodes matmul per graph, medians)", '',
        "| config | total ms/ubatch | vs default | " + ($shapes -join ' ms | ') + ' ms | worst rel_rms |',
        '|---|--:|--:|' + ('--:|' * $shapes.Count) + '--:|')
$summ = foreach ($name in $names) {
    $c = $ok | Where-Object { $_.config -eq $name }
    if (-not $c) { [pscustomobject]@{ name = $name; total = [double]::MaxValue; line = "| $name | failed | | " + ('| ' * $shapes.Count) + '|' }; continue }
    $tot = Get-Median (($c | Where-Object { $_.shape -eq $shapes[0] }).total_ms)
    $cells = foreach ($s in $shapes) { '{0:N2}' -f (Get-Median (($c | Where-Object { $_.shape -eq $s }).ms)) }
    $worst = ($c | Measure-Object rel_rms -Maximum).Maximum
    $sp = if ($base) { '{0:N3}x' -f ($base / $tot) } else { '' }
    [pscustomobject]@{ name = $name; total = $tot; line = ("| {0} | {1:N1} | {2} | {3} | {4:0.00e+0} |" -f $name, $tot, $sp, ($cells -join ' | '), $worst) }
}
$md += ($summ | Sort-Object total | ForEach-Object line)
$md += '', "configs: BLOCK_SIZE,BM,BN,BK,WM,WN,WMITER,TM,TN,TK,WARP", ''
foreach ($k in $configs.Keys) { $md += "- ``$k`` = ``$(if ($configs[$k]) { $configs[$k] } else { 'llama.cpp default for this device: 128,64,64,32,64,32,2,4,2,1,64' })``" }
$md | Out-File -Encoding ascii (Join-Path $out 'summary.md')
$md -join "`n"
"saved: $out"



