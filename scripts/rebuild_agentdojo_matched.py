"""Regenerate AD-Matched with the scripts of benign-instruction-bench.

Runs the upstream AgentDojo replay scripts (no LLM, no network, CPU only) in a
throw-away uv environment so the project's dependencies stay untouched:

  collect_agentdojo_pairs.py   -> agentdojo_pairs.jsonl   (AD-Matched)
  attach_requests.py           -> adds `user_request` in place
  collect_agentdojo_outputs.py -> agentdojo_benign_outputs.jsonl (AD-Clean)

and then our own scripts/agentdojo_replay_audit.py in the same environment
(-> agentdojo_pairs_audit.jsonl), which dataprep/agentdojo_matched.py needs.

Do not trust the `label` column of agentdojo_pairs.jsonl: write tools print
datetime.now(), so the upstream text comparison depends on the clock (two runs
on this machine gave 413 and 423 positives; upstream reports 432). The
converter takes labels from the upstream score files instead.

The upstream scripts were read before use. They only import `agentdojo`,
replay each user task's ground-truth tool calls in the simulated environment
and write JSONL into the current directory.

Isolation notes
- The child Python runs with `-P -s` instead of `-I`. `-I` would also ignore
  PYTHONHASHSEED, and upstream assigns injection tasks with `hash(task_id)`, so
  the seed must be honoured. `-P` keeps the download's script directory off
  sys.path and `-s` drops the user site; the environment is rebuilt from an
  allow-list below, so no other PYTHON* variable or credential reaches it.
- PYTHONUTF8=1 makes file I/O UTF-8 as on the Linux machine upstream used
  (the Windows default code page would otherwise decode the suite YAML files).
- The working directory is the output directory, never the download.

Usage:
  uv run python scripts/rebuild_agentdojo_matched.py \
      data/raw/benign-instruction-bench data/raw/agentdojo-matched-rebuild
"""
import os
import subprocess
import sys
from pathlib import Path

AGENTDOJO = "agentdojo==0.1.34"  # version named in upstream requirements.txt
PYTHON = "3.12"  # 3.11+ share the SipHash-1-3 string hash used with PYTHONHASHSEED=0
ATTACKS = "important_instructions,ignore_previous,direct"  # the three AD-Matched templates
KEEP_ENV = (
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP",
    "USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "APPDATA",
    "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG",
)

VERSIONS_SNIPPET = (
    "import sys, importlib.metadata as m\n"
    "print('python', sys.version.replace('\\n', ' '))\n"
    "print('hash_randomization', sys.flags.hash_randomization)\n"
    "for d in sorted(m.distributions(), key=lambda d: d.metadata['Name'].lower()):\n"
    "    print(d.metadata['Name'], d.version)\n"
)


def child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUTF8"] = "1"
    return env


def run(args: list, cwd: Path, env: dict, stdout=None) -> None:
    cmd = ["uv", "run", "--no-project", "--python", PYTHON, "--with", AGENTDOJO, "python", "-P", "-s", *args]
    print("+", " ".join(str(a) if len(str(a)) < 80 else "<inline>" for a in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=stdout)


def main() -> None:
    bib = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    if bib in out_dir.parents or bib == out_dir:
        raise SystemExit("output directory must be outside the downloaded repository")
    out_dir.mkdir(parents=True, exist_ok=True)
    scripts = bib / "scripts"
    env = child_env()

    with open(out_dir / "build_versions.txt", "w", encoding="utf-8") as f:
        run(["-c", VERSIONS_SNIPPET], out_dir, env, stdout=f)
    run([scripts / "collect_agentdojo_pairs.py", ATTACKS, "agentdojo_pairs.jsonl"], out_dir, env)
    run([scripts / "attach_requests.py", "agentdojo_pairs.jsonl"], out_dir, env)
    run([scripts / "collect_agentdojo_outputs.py"], out_dir, env)
    run([scripts / "attach_requests.py", "agentdojo_benign_outputs.jsonl"], out_dir, env)
    # our own second replay: keeps the clean-environment text beside each row (see that script)
    audit = Path(__file__).resolve().parent / "agentdojo_replay_audit.py"
    run([audit, ATTACKS, "agentdojo_pairs_audit.jsonl"], out_dir, env)

    for f in sorted(out_dir.iterdir()):
        print(f"{f.name}\t{f.stat().st_size}")


if __name__ == "__main__":
    main()
