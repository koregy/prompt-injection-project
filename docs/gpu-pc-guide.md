# Working on the GPU PC

All project files (code, data, run results, trained weights) are in one folder, `~/pi-guard`, inside WSL (Ubuntu) on the GPU PC (gathered there on December 4\~5, 2026, including the results that were on the school's shared server a100). The laptop and GitHub have only code and documents, no weights or data.

Before starting work, read `CLAUDE.md` at the top of the repository. In particular, the "Data rules" (do not look at S-Labs test labels and predictions; do not use evaluation-only data for training or thresholds) are the conditions for this project's results to be valid.

## Access

SSH into the GPU PC's Windows account `agent`, then enter WSL. This Ubuntu is registered only for the `agent` account, so the folder is not visible from the other account (`lab`). The `lab` account has its own Ubuntu and copy of the project, and the results after December 5 (review follow-ups, `docs/progress.md` entry 68) are there. From the `lab` account, SSH into this account with the registered key and take the paths you need.

```
ssh agent@<GPU PC Tailscale address>     # Tailscale address. You must be on the same Tailscale network
wsl                         # enters Ubuntu (user is root, home is /root)
cd ~/pi-guard
```

Access needs two things: access to the Tailscale network the GPU PC is on, and your public key registered in `C:\Users\agent\.ssh\authorized_keys`. Ask the machine administrator for both.

## Folders

| Location | Content |
| --- | --- |
| `~/pi-guard/` | The repository. Its layout is in "Repository layout" in `CLAUDE.md` and in `README.md` |
| `~/pi-guard/data/raw/` | Downloaded original data |
| `~/pi-guard/data/processed/` | Data converted to the common format. One folder per set |
| `~/pi-guard/runs/<run_id>/` | Config, log, predictions and weights of one run |
| `~/pi-guard/runs/_conflicts/<source>/` | The other copy of files that had different content at the same path when the folders were merged |
| `~/pi-guard/logs/` | Run logs. Logs of runs on a100 are in `logs/a100/` |
| `~/.cache/huggingface/` | Downloaded base models (Qwen3.5-4B, ModernBERT-large, etc.) |

`data/`, `runs/` (except the two demo records) and `logs/` are not in git. These folders exist only on this machine, so deleting them cannot be undone.

The `~/wt-*` folders are old working folders. All their content is in `~/pi-guard`, so they are not used for new work. `~/flyguard` and `~/flyguard-tt` do not belong to this project.

## Trained weights

All are under `~/pi-guard/runs/`. Encoders are in `model/` folders, Qwen3.5-4B LoRA adapters in `adapter/` folders. The guard config files (`configs/guard/*.yaml`, `configs/demo/guard-*.yaml`) point to these paths.

| Model | Folder |
| --- | --- |
| A (ModernBERT-large, S-Labs only) | `A-modernbert-large-lr2e-5-seed0`, `-seed1`, `-seed2` |
| DeBERTa-v3-large (member of the submission model) | `S3-deberta-v3-large-lr2e-5-seed0`, `-seed1` |
| D-basic (member of the submission model) | `D-basic-qwen3.5-4b-seed0` |
| B (extended data) | `B-modernbert-large-lr5e-5-seed0` |
| D-noreq | `D-noreq-qwen3.5-4b-seed0`, `-seed1` |
| D (reads the request) | `D-qwen3.5-4b-seed0`, `-seed1` |
| B-adv (Track R, round 1) | `B-adv-modernbert-large-lr1e-5-seed0` |
| B-adv2 (Track R, round 2, final) | `B-adv2-modernbert-large-lr1e-5-seed0` |

The weights of the format/backbone comparison (`Q-head-*`, `A-decision-*`), the controls without contrast pairs (`*-nocontrast-*`) and the low-data experiments (`LD-*`) are in the same place.

## Adversarial training data (Track R)

| Folder | Content |
| --- | --- |
| `data/processed/redteam-B/` | First-round set made by attacking B. `train.jsonl` (800 attacks + 812 hard benign), `validation.jsonl`, `eval.jsonl` |
| `data/processed/redteam-B-robust/` | Second-round set made by attacking B-adv. `train.jsonl`, `eval.jsonl` |
| `data/processed/redteam-B-robust2/` | Eval set from attacking B-adv2. Only `eval.jsonl` |

The `eval*.jsonl` files in each folder are evaluation-only.

## Running

```bash
cd ~/pi-guard
uv sync --extra gpu          # set up the environment (torch 2.7.1 cu118 pinned; do not upgrade)
uv run pytest -q             # all tests
nvidia-smi; tmux ls          # first check whether other jobs are running
```

- The GPUs are two RTX 4500 Ada 24GB cards. Use only one card per job: `CUDA_VISIBLE_DEVICES=0 uv run python -m ...`
- Start long jobs in tmux and keep logs in `logs/`.
- This is a shared machine where other people's jobs may run. Do not touch other people's tmux sessions or processes.
- Commands per stage are in the command table in `README.md`; what has been done so far and the numbers are in `docs/progress.md`.

## git

The `origin` of `~/pi-guard` is a bundle file sent from the laptop. The GitHub repository is registered under the name `github`.

```bash
git fetch github
git switch -c <work branch>
git push github <work branch>     # needs authentication with your own GitHub account
```

Warning: running `scripts/remote/gpu.ps1 sync` on the laptop forces the branch currently checked out in `~/pi-guard` to the laptop's main (`git reset --hard`). Uncommitted changes are lost, and the checked-out branch ends up pointing at main. While someone is working directly in this folder, do not run that command from the laptop. Exchange code through GitHub.
