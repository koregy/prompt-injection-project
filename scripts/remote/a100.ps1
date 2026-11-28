<#
Drive the school's shared server (ssh a100; host name v100, user user5) from the laptop.
Everything of this project lives under ~/pi-guard-a100 there; nothing else in
that home directory is read or changed. Only PowerShell's ssh can log in.

  scripts/remote/a100.ps1 sync                 # bundle the current branch (committed code only), check it out, uv sync --extra gpu
  scripts/remote/a100.ps1 data                 # copy data/processed/s-labs/train.jsonl (nothing else)
  scripts/remote/a100.ps1 bash -Script '...'   # run bash in ~/pi-guard-a100/repo with the project environment
  scripts/remote/a100.ps1 fetch -Path runs/<run_id>/oof   # copy back, *.adapter folders excluded

Layout on a100:
  ~/pi-guard-a100/repo       clone of the bundle (runs/, data/, .venv inside)
  ~/pi-guard-a100/hf         HF_HOME (model cache)
  ~/pi-guard-a100/uv-cache   UV_CACHE_DIR; ~/pi-guard-a100/uv-python UV_PYTHON_INSTALL_DIR
  ~/pi-guard-a100/logs       chain logs;  ~/pi-guard-a100/tmp TMPDIR
#>
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('sync', 'data', 'bash', 'fetch')][string]$Action,
    [string]$Script,
    [string]$Path,
    [string]$MainRepo = 'C:/Users/bigch/Desktop/prompt-injection-project'
)
$ErrorActionPreference = 'Stop'
$Root = '~/pi-guard-a100'
$Env = @'
set -e
ROOT=$HOME/pi-guard-a100
export PATH=$HOME/.local/bin:$PATH HF_HOME=$ROOT/hf UV_CACHE_DIR=$ROOT/uv-cache \
  UV_PYTHON_INSTALL_DIR=$ROOT/uv-python TMPDIR=$ROOT/tmp
mkdir -p $ROOT/hf $ROOT/uv-cache $ROOT/uv-python $ROOT/tmp $ROOT/logs
'@

function Invoke-Remote([string]$Body, [string]$Dir = "$Root/repo") {
    # The script goes over base64-encoded, so no quoting or line-ending survives from PowerShell.
    $text = ($Env + "`n" + "cd $Dir`n" + $Body + "`n") -replace "`r", ''
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text))
    ssh a100 "echo $b64 | base64 -d | bash"
    if ($LASTEXITCODE) { throw "remote command failed ($LASTEXITCODE)" }
}

switch ($Action) {
    'sync' {
        $branch = (git rev-parse --abbrev-ref HEAD).Trim()
        $commit = (git rev-parse HEAD).Trim()
        $bundle = Join-Path ([IO.Path]::GetTempPath()) 'pi-guard-a100.bundle'
        git bundle create $bundle $branch
        if ($LASTEXITCODE) { throw 'git bundle failed' }
        ssh a100 "mkdir -p $Root"
        scp $bundle "a100:pi-guard-a100/repo.bundle"
        if ($LASTEXITCODE) { throw 'scp failed' }
        Remove-Item $bundle
        Invoke-Remote @"
mkdir -p repo && cd repo
if [ ! -d .git ]; then git init -q; fi
git fetch -q ../repo.bundle "+refs/heads/${branch}:refs/remotes/bundle/${branch}"
git checkout -q --detach $commit
git log --oneline -1
uv sync --extra gpu
"@ $Root
    }
    'data' {
        ssh a100 "mkdir -p $Root/repo/data/processed/s-labs"
        scp "$MainRepo/data/processed/s-labs/train.jsonl" "a100:pi-guard-a100/repo/data/processed/s-labs/train.jsonl"
        if ($LASTEXITCODE) { throw 'scp failed' }
    }
    'bash' { Invoke-Remote $Script }
    'fetch' {
        if (-not $Path) { throw 'fetch needs -Path' }
        $parent = Split-Path $Path -Parent
        New-Item -ItemType Directory -Force $parent | Out-Null
        Invoke-Remote "tar --exclude='*.adapter' -czf $Root/tmp/fetch.tgz $Path"
        scp "a100:pi-guard-a100/tmp/fetch.tgz" fetch.tgz
        if ($LASTEXITCODE) { throw 'scp failed' }
        tar -xzf fetch.tgz
        Remove-Item fetch.tgz
    }
}
