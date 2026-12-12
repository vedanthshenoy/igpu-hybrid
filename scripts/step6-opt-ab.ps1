# Step 6: A/B the flash-attention shader options on one tile with tools\bin\fa_tune.exe (Qwen2.5-1.5B shape).
# GGML_VK_FA_OPT bits: 1 = uvec2 K/V loads, 2 = P*V fma, 4 = K/V register prefetch, 8 = f32 Q/K in shared memory, 16 = Q in registers.
# Each option set runs once per round, order reversed every other round; prints whole-prefill attention ms and worst rel_rms.
param([string]$Bin = 'C:\Users\buzzv\igpu-lab\bin-dev', [string]$Tile = '16,16,4,256,16,1,0', [int[]]$Opts = @(0, 1, 2, 4, 7), [int]$Rounds = 2, [string[]]$Extra = @())
$exe = Join-Path $PSScriptRoot '..\tools\bin\fa_tune.exe'
$env:PATH = "$Bin;$env:PATH"
$rows = @()
for ($r = 1; $r -le $Rounds; $r++) {
    $order = if ($r % 2) { $Opts } else { $Opts[($Opts.Count - 1)..0] }
    foreach ($o in $order) {
        $env:GGML_VK_FA_OPT = "$o"
        if ($Tile -ne 'default') { $env:GGML_VK_FA_SCALAR = $Tile; $env:GGML_VK_FA_SCALAR_HS128 = $Tile }
        $txt = & $exe --dir $Bin --reps 5 @Extra 2>&1 | Out-String
        Remove-Item Env:GGML_VK_FA_OPT, Env:GGML_VK_FA_SCALAR, Env:GGML_VK_FA_SCALAR_HS128 -EA SilentlyContinue
        $g = { param($k) $x = [regex]::Match($txt, "TOTAL $k ([\d.]+)"); if ($x.Success) { [double]$x.Groups[1].Value } else { [double]::NaN } }
        $w = [regex]::Match($txt, 'WORST rel_rms ([\d.e+-]+)')
        $rows += [pscustomobject]@{ round = $r; opt = $o; pp512 = (& $g 'fa_ms_pp512'); pp2048 = (& $g 'fa_ms_pp2048'); pp4096 = (& $g 'fa_ms_pp4096'); rel = $(if ($w.Success) { $w.Groups[1].Value } else { 'FAIL' }) }
    }
}
$rows | Format-Table -AutoSize | Out-String
