<#
S7: build equal-weight ensembles and score them with eval.score (laptop).
No test data is touched: the sets are S-Labs train (out-of-fold scores) and
S-Labs validation.

  scripts/s7_evaluate.ps1 -Deberta S3-deberta-v3-large-lr2e-5-seed0 [-Deberta2 S3-deberta-v3-large-lr2e-5-seed1] [-Out runs/S7-ensemble]

Run folders are looked up in this checkout's runs/ first, then in the main
repository's runs/ (A seed 0, D-basic). Reports go to <Out>/reports/.
#>
param(
    [Parameter(Mandatory)][string]$Deberta,
    [string]$Deberta2,   # optional second DeBERTa seed
    [string]$Out = 'runs/S7-ensemble',
    [string]$MainRepo = 'C:/Users/bigch/Desktop/prompt-injection-project'
)
$ErrorActionPreference = 'Stop'
$Data = "$MainRepo/data/processed/s-labs"

function Find-Run([string]$Id) {
    foreach ($root in @('runs', "$MainRepo/runs")) { if (Test-Path "$root/$Id") { return "$root/$Id" } }
    throw "run $Id not found"
}
$A0 = Find-Run 'A-modernbert-large-lr2e-5-seed0'
$A1 = Find-Run 'A-modernbert-large-lr2e-5-seed1'
$A2 = Find-Run 'A-modernbert-large-lr2e-5-seed2'
$DB = Find-Run $Deberta
$DQ = Find-Run 'D-basic-qwen3.5-4b-seed0'
$DB1 = if ($Deberta2) { Find-Run $Deberta2 } else { $null }
$val = 'preds/s-labs__validation.jsonl'

function New-Ensemble([string]$Name, [string[]]$Members, [string]$Mode = 'prob') {
    $path = "$Out/preds/$Name.jsonl"
    uv run python scripts/ensemble_preds.py --mode $Mode --out $path @Members | Out-Null
    if ($LASTEXITCODE) { throw "ensemble $Name failed" }
    return $path
}

function Invoke-Score([string]$Name, [string]$DataFile, [string]$Preds, [string]$Compare, [switch]$InSampleThresholds) {
    $args_ = @('--data', $DataFile, '--preds', $Preds, '--out', "$Out/reports/$Name.json")
    if ($InSampleThresholds) { $args_ += @('--threshold-data', $DataFile, '--threshold-preds', $Preds) }
    if ($Compare) {
        $args_ += @('--compare-preds', $Compare)
        if ($InSampleThresholds) { $args_ += @('--compare-threshold-preds', $Compare) }
    }
    uv run python -m eval.score @args_ | Out-Null
    if ($LASTEXITCODE) { throw "score $Name failed" }
}

# ---- out-of-fold scores on S-Labs train (same folds for every member) ----
$oof = [ordered]@{}
$oof['A0'] = New-Ensemble 'oof__A0' @("$A0/oof")
$oof['A1'] = New-Ensemble 'oof__A1' @("$A1/oof")
$oof['A2'] = New-Ensemble 'oof__A2' @("$A2/oof")
$oof['DB'] = New-Ensemble 'oof__DB' @("$DB/oof")
$oof['A0+A1'] = New-Ensemble 'oof__A0+A1' @($oof['A0'], $oof['A1'])
$oof['A3'] = New-Ensemble 'oof__A3' @($oof['A0'], $oof['A1'], $oof['A2'])
$oof['A0+DB'] = New-Ensemble 'oof__A0+DB' @($oof['A0'], $oof['DB'])
$oof['A0+DB.logit'] = New-Ensemble 'oof__A0+DB.logit' @($oof['A0'], $oof['DB']) 'logit'
$oof['A3m+DB'] = New-Ensemble 'oof__A3m+DB' @($oof['A3'], $oof['DB'])   # seed mean, then backbone mean
$oof['A3+DB'] = New-Ensemble 'oof__A3+DB' @($oof['A0'], $oof['A1'], $oof['A2'], $oof['DB'])
if ($DB1) {
    $oof['DB1'] = New-Ensemble 'oof__DB1' @("$DB1/oof")
    $oof['DB2m'] = New-Ensemble 'oof__DB2m' @($oof['DB'], $oof['DB1'])
    $oof['A3m+DB2m'] = New-Ensemble 'oof__A3m+DB2m' @($oof['A3'], $oof['DB2m'])
}
foreach ($k in $oof.Keys) { Invoke-Score "oof__$k" "$Data/train.jsonl" $oof[$k] -InSampleThresholds }
$pairs = @(
    @('A1', 'A0'), @('A2', 'A0'), @('DB', 'A0'), @('A0+A1', 'A0'), @('A3', 'A0'), @('A0+DB', 'A0'),
    @('A0+DB', 'DB'), @('A0+DB', 'A0+A1'), @('A3m+DB', 'A3'), @('A3+DB', 'A3'), @('A3m+DB', 'A0+DB'),
    @('A0+DB.logit', 'A0+DB')
)
if ($DB1) { $pairs += @(@('DB1', 'DB'), @('DB2m', 'DB'), @('A3m+DB2m', 'A3m+DB'), @('A3m+DB2m', 'A3'), @('A3m+DB2m', 'A0')) }
foreach ($p in $pairs) {
    Invoke-Score "oof__cmp__$($p[0])_vs_$($p[1])" "$Data/train.jsonl" $oof[$p[0]] $oof[$p[1]] -InSampleThresholds
}

# ---- S-Labs validation ----
$v = [ordered]@{}
$v['A0'] = "$A0/$val"; $v['A1'] = "$A1/$val"; $v['A2'] = "$A2/$val"; $v['DB'] = "$DB/$val"; $v['D'] = "$DQ/$val"
$v['A3'] = New-Ensemble 'val__A3' @($v['A0'], $v['A1'], $v['A2'])
$v['A0+DB'] = New-Ensemble 'val__A0+DB' @($v['A0'], $v['DB'])
$v['A3+DB'] = New-Ensemble 'val__A3+DB' @($v['A0'], $v['A1'], $v['A2'], $v['DB'])
$v['A3m+DB'] = New-Ensemble 'val__A3m+DB' @($v['A3'], $v['DB'])          # seed mean, then backbone mean
$v['A0+D'] = New-Ensemble 'val__A0+D' @($v['A0'], $v['D'])
$v['A0+DB+D'] = New-Ensemble 'val__A0+DB+D' @($v['A0'], $v['DB'], $v['D'])
$v['A3m+DB+D'] = New-Ensemble 'val__A3m+DB+D' @($v['A3'], $v['DB'], $v['D'])
$v['A3m+DB+D.logit'] = New-Ensemble 'val__A3m+DB+D.logit' @($v['A3'], $v['DB'], $v['D']) 'logit'
if ($DB1) {
    $v['DB1'] = "$DB1/$val"
    $v['DB2m'] = New-Ensemble 'val__DB2m' @($v['DB'], $v['DB1'])
    $v['A3m+DB2m'] = New-Ensemble 'val__A3m+DB2m' @($v['A3'], $v['DB2m'])
    $v['A3m+DB2m+D'] = New-Ensemble 'val__A3m+DB2m+D' @($v['A3'], $v['DB2m'], $v['D'])
}
foreach ($k in $v.Keys) { Invoke-Score "val__$k" "$Data/validation.jsonl" $v[$k] -InSampleThresholds }
$pairs = @(
    @('A1', 'A0'), @('A2', 'A0'), @('DB', 'A0'), @('D', 'A0'), @('A3', 'A0'), @('A0+DB', 'A0'),
    @('A3m+DB', 'A3'), @('A3m+DB', 'A0'), @('A3m+DB+D', 'A3m+DB'), @('A3m+DB+D', 'D'), @('A0+D', 'D'),
    @('A3m+DB', 'D'), @('A0+DB+D', 'D')
)
if ($DB1) {
    $pairs += @(@('DB1', 'DB'), @('DB2m', 'DB'), @('A3m+DB2m', 'A3m+DB'), @('A3m+DB2m', 'A3'), @('A3m+DB2m', 'A0'),
                @('A3m+DB2m+D', 'D'), @('A3m+DB2m+D', 'A3m+DB2m'))
}
foreach ($p in $pairs) {
    Invoke-Score "val__cmp__$($p[0])_vs_$($p[1])" "$Data/validation.jsonl" $v[$p[0]] $v[$p[1]] -InSampleThresholds
}
"reports in $Out/reports"
