<#
Run work on the GPU PC (WSL Ubuntu, repo at ~/pi-guard) from the laptop.
Use the PowerShell tool: only Windows OpenSSH can use the key agent.

  scripts/remote/gpu.ps1 bash -Script 'nvidia-smi; tmux ls'
  scripts/remote/gpu.ps1 bash -File scratch/job.sh
  scripts/remote/gpu.ps1 sync                 # push committed main to the GPU PC and uv sync
  scripts/remote/gpu.ps1 fetch -Path runs/A-x # copy a run folder back (no model weights)
  scripts/remote/gpu.ps1 push -Path data/processed/x  # copy a git-ignored folder or file to the GPU PC

Long jobs: start them in tmux inside the bash script and return; do not keep
the ssh session open. Example:
  tmux new-session -d -s NAME "cd ~/pi-guard && CUDA_VISIBLE_DEVICES=0 uv run python -m train.encoder --config X > logs/NAME.log 2>&1"
#>
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('bash', 'sync', 'fetch', 'push')][string]$Action,
    [string]$Script,
    [string]$File,
    [string]$Path
)
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Prelude = 'export PATH="$HOME/.local/bin:$PATH" UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1; cd ~/pi-guard 2>/dev/null || cd ~' + "`n"

function Invoke-Remote([string]$Command) {
    $text = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; `$ProgressPreference = 'SilentlyContinue'; " + $Command
    $b64 = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($text))
    ssh -o BatchMode=yes -o ServerAliveInterval=10 gpu-pc "powershell -NoProfile -NonInteractive -EncodedCommand $b64" 2>$null |
        Where-Object { $_ -notmatch '^#< CLIXML|^<Objs' }
}

function Invoke-Wsl([string]$Bash) {
    $clean = ($Prelude + $Bash) -replace "`r", ''
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($clean))
    Invoke-Remote "wsl -d Ubuntu -- bash -c 'echo $b64 | base64 -d | bash 2>&1'"
}

switch ($Action) {
    'bash' {
        if ($File) { $Script = Get-Content -Raw -Encoding UTF8 $File }
        if (-not $Script) { throw 'give -Script or -File' }
        Invoke-Wsl $Script
    }
    'sync' {
        $bundle = Join-Path $env:TEMP 'pi-guard.bundle'
        git -C $RepoRoot bundle create $bundle main 2>&1 | Out-Null
        scp -o BatchMode=yes $bundle 'gpu-pc:pi-guard/repo.bundle' 2>&1 | Out-Null
        Invoke-Wsl @'
set -e
if [ ! -d ~/pi-guard/.git ]; then git clone -q -b main /mnt/c/Users/agent/pi-guard/repo.bundle ~/pi-guard; fi
cd ~/pi-guard
git pull -q /mnt/c/Users/agent/pi-guard/repo.bundle main
uv sync -q --extra gpu 2>&1 | tail -2
git log --oneline | head -1
'@
    }
    'fetch' {
        if (-not $Path) { throw 'give -Path (relative to the repo, e.g. runs/A-x)' }
        Invoke-Wsl "set -e; tar czf /mnt/c/Users/agent/pi-guard/out.tgz --exclude=model --exclude=adapter --exclude='checkpoint-*' '$Path'; ls -la /mnt/c/Users/agent/pi-guard/out.tgz | awk '{print `$5, ""bytes""}'"
        $local = Join-Path $env:TEMP 'pi-guard-out.tgz'
        scp -o BatchMode=yes 'gpu-pc:pi-guard/out.tgz' $local 2>&1 | Out-Null
        tar -xzf $local -C $RepoRoot
        "fetched $Path"
    }
    'push' {
        if (-not $Path) { throw 'give -Path (relative to the repo, e.g. data/processed/x)' }
        $local = Join-Path $env:TEMP 'pi-guard-in.tgz'
        tar -czf $local -C $RepoRoot $Path
        scp -o BatchMode=yes $local 'gpu-pc:pi-guard/in.tgz' 2>&1 | Out-Null
        Invoke-Wsl "set -e; tar xzf /mnt/c/Users/agent/pi-guard/in.tgz -C ~/pi-guard; ls -la '$Path' | head -5"
    }
}
