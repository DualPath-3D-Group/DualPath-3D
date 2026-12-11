$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$fail = New-Object System.Collections.Generic.List[string]

function Require-File([string]$relativePath) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $relativePath) -PathType Leaf)) {
        $fail.Add("Missing file: $relativePath")
    }
}

function Require-Dir([string]$relativePath) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $relativePath) -PathType Container)) {
        $fail.Add("Missing directory: $relativePath")
    }
}

function Assert-Near([string]$name, [double]$actual, [double]$expected, [double]$tol = 0.0000006) {
    if ([math]::Abs($actual - $expected) -gt $tol) {
        $fail.Add("$name expected $expected, got $actual")
    }
}

@(
    "README.md",
    "index.html",
    "pyproject.toml",
    "src\dualpath3d\__init__.py",
    "src\dualpath3d\data\loaders.py",
    "src\dualpath3d\eval\metrics.py",
    "src\dualpath3d\fastpath\predict.py",
    "src\dualpath3d\geometry\pipeline.py",
    "configs\fastpath_binary.yaml",
    "configs\geometry.json",
    "scripts\run_pipeline.py",
    "demo\index.html",
    "docs\architecture.md",
    "docs\results.md",
    "docs\reproduction.md",
    "docs\limitations.md",
    "docs\provenance.md",
    "results\final\metrics_frozen_seed.json",
    "results\geometry\metrics_frozen_test.json",
    "results\fastpath\binary_metrics.json",
    "src\dualpath3d\fusion\chain.py",
    "scripts\run_chain_cut.py",
    "docs\chain-cut.md",
    "results\final\metrics_chain_cut.json",
    "results\final\metrics_mrf_baseline.json",
    "results\final\e6_import_audit.json"
) | ForEach-Object { Require-File $_ }

@("src\dualpath3d", "scripts", "configs", "data", "results", "docs", "demo") | ForEach-Object {
    Require-Dir $_
}

$final = Get-Content -LiteralPath (Join-Path $root "results\final\metrics_frozen_seed.json") -Raw -Encoding UTF8 | ConvertFrom-Json
Assert-Near "final.dice_macro" $final.dice_macro 0.711249
Assert-Near "final.dice_micro" $final.dice_micro 0.915880
Assert-Near "final.hd95_mm" $final.hd95_mm 2.883331
Assert-Near "final.recall" $final.recall 0.742765
if ($final.n_hit -ne 231) { $fail.Add("final.n_hit expected 231") }
if ($final.n_gt_teeth -ne 311) { $fail.Add("final.n_gt_teeth expected 311") }

$geometry = Get-Content -LiteralPath (Join-Path $root "results\geometry\metrics_frozen_test.json") -Raw -Encoding UTF8 | ConvertFrom-Json
Assert-Near "geometry.dice_macro" $geometry.dice_macro.mean 0.710768
if ($geometry.tooth_recall.hit -ne 233) { $fail.Add("geometry.tooth_recall.hit expected 233") }

$fast = Get-Content -LiteralPath (Join-Path $root "results\fastpath\binary_metrics.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$fastDice = ($fast.results | Where-Object { $_.metric -eq "dice_micro" }).value
$fastRecall = ($fast.results | Where-Object { $_.metric -eq "recall" }).value
Assert-Near "fast.dice_micro" $fastDice 0.916193
Assert-Near "fast.foreground_recall" $fastRecall 0.937875

$forbidden = @(
    "B_fastpath",
    "C_instance_fdi",
    "D_presentation",
    "A_data_eval",
    "data\processed",
    "checkpoints\fastpath_binary\best.pt"
)
foreach ($relative in $forbidden) {
    $path = Join-Path $root $relative
    if (Test-Path -LiteralPath $path) {
        $tracked = @(git -C $root ls-files -- $relative)
        if ($tracked.Count -eq 0) {
            continue
        }
        $fail.Add("Unexpected public artifact or legacy top-level folder: $relative")
    }
}

$mrf = Get-Content -LiteralPath (Join-Path $root "results\final\metrics_mrf_baseline.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$e6 = Get-Content -LiteralPath (Join-Path $root "results\final\metrics_chain_cut.json") -Raw -Encoding UTF8 | ConvertFrom-Json
Assert-Near "mrf.dice_macro" $mrf.summary.dice_macro 0.744834
Assert-Near "mrf.dice_micro" $mrf.summary.dice_micro 0.916289
Assert-Near "mrf.hd95_mm" $mrf.summary.hd95_mm 2.499287
Assert-Near "e6.dice_macro" $e6.summary.dice_macro 0.749536
Assert-Near "e6.dice_micro" $e6.summary.dice_micro 0.915638
Assert-Near "e6.hd95_mm" $e6.summary.hd95_mm 2.482843
if ($mrf.summary.n_hit -ne 269 -or $e6.summary.n_hit -ne 270) { $fail.Add("E6 hit comparison expected 269 -> 270") }
if ($e6.summary.n_cases -ne 24 -or $e6.summary.n_gt_teeth -ne 311) { $fail.Add("E6 expected 24 cases and 311 GT teeth") }
if ($e6.per_case.Count -ne 24 -or $mrf.per_case.Count -ne 24) { $fail.Add("E6 per-case evidence missing") }
if ($e6.summary.violations -ne 0 -or $e6.summary.routed_cases -ne 12) { $fail.Add("E6 expected 0 violations and 12 routed cases") }

if ($fail.Count -gt 0) {
    Write-Host "FAIL: $($fail.Count) issue(s)"
    $fail | ForEach-Object { Write-Host " - $_" }
    exit 1
}

Write-Host "Product structure: README -> src -> scripts -> results -> docs -> demo"
Write-Host "Final: dice_macro=0.711249, dice_micro=0.915880, hd95_mm=2.883331, hit=231/311"
Write-Host "E6 exploratory: dice_macro=0.749536, dice_micro=0.915638, hd95_mm=2.482843, hit=270/311; tau pending val"
Write-Host "PASS: DualPath-3D product package verified"
