$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$fail = New-Object System.Collections.Generic.List[string]

function Require-File([string]$relativePath) {
    $path = Join-Path $root $relativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        $fail.Add("Missing file: $relativePath")
    }
}

function Require-Dir([string]$relativePath) {
    $path = Join-Path $root $relativePath
    if (-not (Test-Path -LiteralPath $path -PathType Container)) {
        $fail.Add("Missing directory: $relativePath")
    }
}

function Assert-Near([string]$name, [double]$actual, [double]$expected, [double]$tolerance = 0.0000006) {
    if ([math]::Abs($actual - $expected) -gt $tolerance) {
        $fail.Add("$name expected $expected, got $actual")
    }
}

@(
    "README.md",
    "A_data_eval\metrics\metrics_frozen_seed.json",
    "A_data_eval\metrics\metrics_frozen_order.json",
    "A_data_eval\metrics\metrics_val_seed.json",
    "B_fastpath\dp3d\eval\metrics.py",
    "B_fastpath\dp3d\fastpath\predict.py",
    "B_fastpath\configs\fastpath_binary.yaml",
    "B_fastpath\results\metrics_fast_binary.json",
    "B_fastpath\results\metrics_fast.json",
    "C_instance_fdi\dp3d_c\pipeline.py",
    "C_instance_fdi\results\metrics_frozen_test.json",
    "D_presentation\demo\D_demo.html",
    "D_presentation\results\metrics_source\metrics_frozen_seed.json"
) | ForEach-Object { Require-File $_ }

@(
    "A_data_eval",
    "B_fastpath",
    "C_instance_fdi",
    "D_presentation"
) | ForEach-Object { Require-Dir $_ }

$rootMarkdownCount = (Get-ChildItem -LiteralPath $root -File -Filter "*.md").Count
if ($rootMarkdownCount -lt 2) {
    $fail.Add("Expected README plus delivery manifest at repository root")
}
$docsFileCount = (Get-ChildItem -LiteralPath (Join-Path $root "docs") -File).Count
if ($docsFileCount -lt 2) {
    $fail.Add("Expected at least two governance documents under docs")
}
$aSourceCount = (Get-ChildItem -LiteralPath (Join-Path $root "A_data_eval") -File -Filter "*2026-11-13.md").Count
if ($aSourceCount -lt 2) {
    $fail.Add("Expected final metrics source and A report dated 2026-11-13")
}

$finalPath = Join-Path $root "A_data_eval\metrics\metrics_frozen_seed.json"
if (Test-Path -LiteralPath $finalPath) {
    $final = Get-Content -LiteralPath $finalPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Near "final.dice_macro" $final.dice_macro 0.711249
    Assert-Near "final.dice_micro" $final.dice_micro 0.915880
    Assert-Near "final.hd95_mm" $final.hd95_mm 2.883331
    Assert-Near "final.recall" $final.recall 0.742765
    if ($final.n_hit -ne 231) { $fail.Add("final.n_hit expected 231, got $($final.n_hit)") }
    if ($final.n_gt_teeth -ne 311) { $fail.Add("final.n_gt_teeth expected 311, got $($final.n_gt_teeth)") }
    if ($final.config_hash -ne "c9187cc6d62ae57f") {
        $fail.Add("final.config_hash mismatch: $($final.config_hash)")
    }
}

$cPath = Join-Path $root "C_instance_fdi\results\metrics_frozen_test.json"
if (Test-Path -LiteralPath $cPath) {
    $c = Get-Content -LiteralPath $cPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Assert-Near "C.dice_macro" $c.dice_macro.mean 0.710768
    Assert-Near "C.dice_micro" $c.dice_micro.mean 0.915925
    Assert-Near "C.hd95_mm" $c.hd95_mm.mean 2.888491
    if ($c.tooth_recall.hit -ne 233) { $fail.Add("C.tooth_recall.hit expected 233") }
    if ($c.tooth_recall.gt -ne 311) { $fail.Add("C.tooth_recall.gt expected 311") }
}

$bPath = Join-Path $root "B_fastpath\results\metrics_fast_binary.json"
if (Test-Path -LiteralPath $bPath) {
    $b = Get-Content -LiteralPath $bPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $bDice = ($b.results | Where-Object { $_.metric -eq "dice_micro" }).value
    $bRecall = ($b.results | Where-Object { $_.metric -eq "recall" }).value
    Assert-Near "B.dice_micro" $bDice 0.916193
    Assert-Near "B.foreground_recall" $bRecall 0.937875
}

$forbidden = @(
    "B_fastpath\data\processed",
    "B_fastpath\checkpoints",
    "B_fastpath\results\mask_fast_binary",
    "C_instance_fdi\results\mask_inst",
    "D_presentation\viewer3d\viewer_data.js"
)
foreach ($relative in $forbidden) {
    if (Test-Path -LiteralPath (Join-Path $root $relative)) {
        $fail.Add("Public boundary violation: $relative")
    }
}

$large = Get-ChildItem -LiteralPath $root -Recurse -File -Force |
    Where-Object { $_.FullName -notmatch "\\.git\\" -and $_.Length -gt 20MB }
foreach ($item in $large) {
    $fail.Add("Unexpected file over 20 MB: $($item.FullName.Substring($root.Length + 1))")
}

if ($fail.Count -gt 0) {
    Write-Host "FAIL: $($fail.Count) issue(s)"
    $fail | ForEach-Object { Write-Host " - $_" }
    exit 1
}

$aFiles = (Get-ChildItem -LiteralPath (Join-Path $root "A_data_eval") -Recurse -File -Force).Count
$bFiles = (Get-ChildItem -LiteralPath (Join-Path $root "B_fastpath") -Recurse -File -Force).Count
$cFiles = (Get-ChildItem -LiteralPath (Join-Path $root "C_instance_fdi") -Recurse -File -Force).Count
$dFiles = (Get-ChildItem -LiteralPath (Join-Path $root "D_presentation") -Recurse -File -Force).Count

Write-Host "A_data_eval: $aFiles files"
Write-Host "B_fastpath:  $bFiles files"
Write-Host "C_instance_fdi: $cFiles files"
Write-Host "D_presentation: $dFiles files"
Write-Host "Final: dice_macro=0.711249, dice_micro=0.915880, hd95_mm=2.883331, hit=231/311"
Write-Host "PASS: final delivery package verified"
