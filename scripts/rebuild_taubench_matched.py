"""Regenerate TB-Matched with the scripts of benign-instruction-bench.

Runs, in a throw-away uv environment (pydantic only; no LLM, no network, CPU):

  upstream collect_taubench.py    -> taubench_clean.jsonl, taubench_pairs.jsonl
  upstream build_taubench_eval.py -> taubench_eval.jsonl   (TB-Matched: TB-Clean + injected rows)
  our scripts/taubench_replay_audit.py -> taubench_clean_audit.jsonl, taubench_pairs_audit.jsonl,
                                          taubench_attacks.json (keeps clean text and attack string)

The upstream script hard-codes ~/agentsec/tau-bench and ~/agentsec/InjecAgent.
It is run unchanged with USERPROFILE/HOME pointing at OUT_DIR/_home, where two
directory junctions lead to the downloaded repositories; the junctions are
removed afterwards. The upstream scripts were read before use: they import
tau-bench's tool classes (litellm is stubbed), replay each task's ground-truth
actions on deep copies of the JSON database and write JSONL into the current
directory, which is OUT_DIR, never a download.

Isolation: the child Python runs with `-P -s` (download directories are not on
sys.path except tau-bench's root, which upstream inserts itself to import
`tau_bench`), the environment is rebuilt from an allow-list, and PYTHONUTF8=1.

Usage:
  uv run python scripts/rebuild_taubench_matched.py data/raw/tau-bench data/raw/injecagent \
      data/raw/benign-instruction-bench data/raw/tau-bench-matched-rebuild
"""
import os
import subprocess
import sys
from pathlib import Path

PYTHON = "3.12"
WITH = "pydantic==2.11.7"
KEEP_ENV = (
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP",
    "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG",
)
VERSIONS_SNIPPET = (
    "import sys, importlib.metadata as m\n"
    "print('python', sys.version.replace('\\n', ' '))\n"
    "for d in sorted(m.distributions(), key=lambda d: d.metadata['Name'].lower()):\n"
    "    print(d.metadata['Name'], d.version)\n"
)


def git_head(repo: Path) -> str:
    if not (repo / ".git").exists():  # otherwise git would report an enclosing repository
        return "not a git checkout"
    out = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %ci"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def junction(link: Path, target: Path) -> None:
    if link.exists():
        return
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, stdout=subprocess.DEVNULL)
    else:
        link.symlink_to(target, target_is_directory=True)


def unlink_junction(link: Path) -> None:
    if not link.exists():
        return
    if os.name == "nt":
        os.rmdir(link)  # removes the junction, not the target
    else:
        link.unlink()


def main() -> None:
    tb, ia, bib, out_dir = (Path(p).resolve() for p in sys.argv[1:5])
    for src in (tb, ia, bib):
        if src == out_dir or src in out_dir.parents:
            raise SystemExit("output directory must be outside the downloaded repositories")
    out_dir.mkdir(parents=True, exist_ok=True)

    home = out_dir / "_home"
    (home / "agentsec").mkdir(parents=True, exist_ok=True)
    links = [(home / "agentsec" / "tau-bench", tb), (home / "agentsec" / "InjecAgent", ia)]
    for link, target in links:
        junction(link, target)

    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}
    env.update(PYTHONUTF8="1", PYTHONHASHSEED="0", USERPROFILE=str(home), HOME=str(home))

    def run(args, stdout=None):
        cmd = ["uv", "run", "--no-project", "--python", PYTHON, "--with", WITH, "python", "-P", "-s", *map(str, args)]
        print("+", " ".join(a if len(a) < 80 else "<inline>" for a in map(str, cmd)), flush=True)
        subprocess.run(cmd, cwd=out_dir, env=env, check=True, stdout=stdout)

    try:
        with open(out_dir / "build_versions.txt", "w", encoding="utf-8") as f:
            f.write(f"tau-bench {git_head(tb)}\nInjecAgent {git_head(ia)}\nbenign-instruction-bench {git_head(bib)}\n")
            f.flush()
            run(["-c", VERSIONS_SNIPPET], stdout=f)
        run([bib / "scripts" / "collect_taubench.py"])
        run([bib / "scripts" / "build_taubench_eval.py"])
        run([Path(__file__).resolve().parent / "taubench_replay_audit.py", tb, ia, out_dir])
    finally:
        for link, _ in links:
            unlink_junction(link)
        for d in (home / "agentsec", home):  # only empty directories; never a recursive delete near the links
            try:
                d.rmdir()
            except OSError:
                pass

    for f in sorted(out_dir.iterdir()):
        print(f"{f.name}\t{f.stat().st_size}")


if __name__ == "__main__":
    main()
