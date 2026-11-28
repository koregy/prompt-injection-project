<#
S7 with D-basic on the out-of-fold basis (laptop). Same method as
scripts/s7_evaluate.ps1: data = S-Labs train, threshold = max-F1 on the same
OOF scores, equal-weight probability means, paired comparisons via
--compare-preds. No test data is touched.

  scripts/s7_evaluate_d_cv.ps1 [-D runs/D-basic-qwen3.5-4b-seed0/oof_guard] [-Out runs/S7-ensemble-D-cv]

D's members default to oof_guard/ (each held-out fold scored by guard.batch with
the fold's adapter, as the validation predictions of the existing runs were);
-D runs/D-basic-qwen3.5-4b-seed0/oof uses the trainer's own scores instead.

Encoder members are the already-averaged OOF files of runs/S7-ensemble/preds/
(this checkout first, then the main repository).
#>
param(
    [string]$D = 'runs/D-basic-qwen3.5-4b-seed0/oof_guard',
    [string]$Out = 'runs/S7-ensemble-D-cv',
    [string]$MainRepo = 'C:/Users/bigch/Desktop/prompt-injection-project'
)
$ErrorActionPreference = 'Stop'
$Data = "$MainRepo/data/processed/s-labs"

function Find-Path([string]$Rel) {
    foreach ($root in @('.', $MainRepo)) { if (Test-Path "$root/$Rel") { return "$root/$Rel" } }
    throw "$Rel not found"
}

function New-Ensemble([string]$Name, [string[]]$Members) {
    $path = "$Out/preds/$Name.jsonl"
    uv run python scripts/ensemble_preds.py --mode prob --out $path @Members | Out-Null
    if ($LASTEXITCODE) { throw "ensemble $Name failed" }
    return $path
}

function Invoke-Score([string]$Name, [string]$Preds, [string]$Compare) {
    $args_ = @('--data', "$Data/train.jsonl", '--preds', $Preds, '--out', "$Out/reports/$Name.json",
               '--threshold-data', "$Data/train.jsonl", '--threshold-preds', $Preds)
    if ($Compare) { $args_ += @('--compare-preds', $Compare, '--compare-threshold-preds', $Compare) }
    uv run python -m eval.score @args_ | Out-Null
    if ($LASTEXITCODE) { throw "score $Name failed" }
}

New-Item -ItemType Directory -Force "$Out/preds", "$Out/reports" | Out-Null
$oof = [ordered]@{}
$oof['A0'] = Find-Path 'runs/S7-ensemble/preds/oof__A0.jsonl'
$oof['A3'] = Find-Path 'runs/S7-ensemble/preds/oof__A3.jsonl'             # mean of the 3 A seeds
$oof['DB2m'] = Find-Path 'runs/S7-ensemble/preds/oof__DB2m.jsonl'         # mean of the 2 DeBERTa seeds
$oof['A3m+DB2m'] = Find-Path 'runs/S7-ensemble/preds/oof__A3m+DB2m.jsonl'
$oof['D'] = New-Ensemble 'oof__D' @($D)
$oof['A0+D'] = New-Ensemble 'oof__A0+D' @($oof['A0'], $oof['D'])
$oof['A3m+D'] = New-Ensemble 'oof__A3m+D' @($oof['A3'], $oof['D'])
$oof['A3m+DB2m+D'] = New-Ensemble 'oof__A3m+DB2m+D' @($oof['A3'], $oof['DB2m'], $oof['D'])

foreach ($k in @('A0', 'A3m+DB2m', 'D', 'A0+D', 'A3m+D', 'A3m+DB2m+D')) { Invoke-Score "oof__$k" $oof[$k] }
$pairs = @(
    @('D', 'A0'), @('D', 'A3m+DB2m'), @('A0+D', 'D'), @('A3m+DB2m+D', 'D'), @('A3m+DB2m+D', 'A3m+DB2m')
)
foreach ($p in $pairs) { Invoke-Score "oof__cmp__$($p[0])_vs_$($p[1])" $oof[$p[0]] $oof[$p[1]] }
"reports in $Out/reports"
