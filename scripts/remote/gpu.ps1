<#
Run work on the GPU PC (WSL Ubuntu) from the laptop.
Use the PowerShell tool: only Windows OpenSSH can use the key agent.

  scripts/remote/gpu.ps1 bash -Script 'nvidia-smi; tmux ls'
  scripts/remote/gpu.ps1 bash -File scratch/job.sh
  scripts/remote/gpu.ps1 sync                 # send the committed current branch and uv sync
  scripts/remote/gpu.ps1 fetch -Path runs/A-x # copy a run folder back (no model weights)
  scripts/remote/gpu.ps1 push -Path data/processed/x  # copy a git-ignored folder or file over

-Dir chooses the remote checkout (default: pi-guard, i.e. ~/pi-guard, which
follows main). A lane working in a git worktree passes its own name, e.g.
-Dir wt-decision, on every call: the helper sends the worktree's current branch
to ~/wt-decision, which shares ~/pi-guard/data through a symlink and has its
own runs/, logs/ and virtual environment. Only committed code is sent.

Long jobs: start them in tmux inside the bash script and return; do not keep
the ssh session open. Example:
  tmux new-session -d -s NAME "cd ~/pi-guard && CUDA_VISIBLE_DEVICES=0 uv run python -m train.encoder --config X > logs/NAME.log 2>&1"
#>
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('bash', 'sync', 'fetch', 'push')][string]$Action,
    [string]$Script,
    [string]$File,
    [string]$Path,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Dir = 'pi-guard',
    [ValidatePattern('^[A-Za-z0-9_.-]+$')][string]$RemoteHost = 'gpu-agent'  # the ssh config alias of the GPU PC
)
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Prelude = 'export PATH="$HOME/.local/bin:$PATH" UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1; cd ~/' + $Dir + ' 2>/dev/null || cd ~' + "`n"
$Share = '/mnt/c/Users/agent/pi-guard'

function Invoke-Remote([string]$Command) {
    $text = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; `$ProgressPreference = 'SilentlyContinue'; " + $Command
    $b64 = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($text))
    ssh -o BatchMode=yes -o ServerAliveInterval=10 $RemoteHost "powershell -NoProfile -NonInteractive -EncodedCommand $b64" 2>$null |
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
        $branch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
        if ($Dir -eq 'pi-guard' -and $branch -ne 'main') { throw "the default checkout follows main; pass -Dir <name> for branch '$branch'" }
        $bundle = Join-Path $env:TEMP "$Dir.bundle"
        git -C $RepoRoot bundle create $bundle $branch 2>&1 | Out-Null
        scp -o BatchMode=yes $bundle "${RemoteHost}:pi-guard/$Dir.bundle" 2>&1 | Out-Null
        Invoke-Wsl @"
set -e
B=$Share/$Dir.bundle
if [ ! -d ~/$Dir/.git ]; then git clone -q -b '$branch' `$B ~/$Dir; fi
cd ~/$Dir
git fetch -q `$B '$branch'
git reset -q --hard FETCH_HEAD
if [ '$Dir' != pi-guard ] && [ ! -e data ]; then ln -s ~/pi-guard/data data; fi
mkdir -p logs runs
uv sync -q --extra gpu 2>&1 | tail -2
git log --oneline | head -1
"@
    }
    'fetch' {
        if (-not $Path) { throw 'give -Path (relative to the repo, e.g. runs/A-x)' }
        Invoke-Wsl "set -e; tar czf $Share/$Dir.out.tgz --exclude=model --exclude=adapter --exclude='*.adapter' --exclude='checkpoint-*' '$Path'; ls -la $Share/$Dir.out.tgz | awk '{print `$5, ""bytes""}'"
        $local = Join-Path $env:TEMP "$Dir.out.tgz"
        scp -o BatchMode=yes "${RemoteHost}:pi-guard/$Dir.out.tgz" $local 2>&1 | Out-Null
        tar -xzf $local -C $RepoRoot
        "fetched $Path"
    }
    'push' {
        if (-not $Path) { throw 'give -Path (relative to the repo, e.g. data/processed/x)' }
        $local = Join-Path $env:TEMP "$Dir.in.tgz"
        tar -czf $local -C $RepoRoot $Path
        scp -o BatchMode=yes $local "${RemoteHost}:pi-guard/$Dir.in.tgz" 2>&1 | Out-Null
        Invoke-Wsl "set -e; tar xzf $Share/$Dir.in.tgz -C ~/$Dir; ls -la '$Path' | head -5"
    }
}
