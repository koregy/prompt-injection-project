"""S1 data check for the S-Labs dataset.

Test split rule: only row count, text length and text duplicates are read.
Test labels are never loaded.

Usage: uv run python -I scripts/inspect_slabs.py data/raw/s-labs
"""
import re
import sys
from pathlib import Path

import pandas as pd

WS = re.compile(r"\s+")


def norm(text: str) -> str:
    return WS.sub(" ", str(text).strip().lower())


def load(root: Path, split: str) -> pd.DataFrame:
    path = root / "data" / f"{split}.csv"
    if split == "test":
        header = pd.read_csv(path, nrows=0).columns.tolist()
        df = pd.read_csv(path, usecols=["text"])
        print(f"[test] columns in file: {header} (only 'text' loaded)")
    else:
        df = pd.read_csv(path)
    df["norm"] = df["text"].map(norm)
    df["chars"] = df["text"].astype(str).str.len()
    df["words"] = df["text"].astype(str).str.split().str.len()
    return df


def main() -> None:
    root = Path(sys.argv[1])
    splits = {s: load(root, s) for s in ("train", "validation", "test")}

    print("\n== rows, labels ==")
    for name, df in splits.items():
        line = f"{name}: rows={len(df)} null_text={int(df['text'].isna().sum())}"
        if "label" in df.columns:
            line += f" labels={df['label'].value_counts().to_dict()}"
        print(line)
    print("total rows:", sum(len(d) for d in splits.values()))

    print("\n== length (chars / words) ==")
    qs = [0.5, 0.9, 0.95, 0.99, 1.0]
    for name, df in splits.items():
        c = df["chars"].quantile(qs).round().astype(int).tolist()
        w = df["words"].quantile(qs).round().astype(int).tolist()
        print(f"{name}: chars p50/p90/p95/p99/max={c} words={w}")
    tr = splits["train"]
    for label, grp in tr.groupby("label"):
        c = grp["chars"].quantile(qs).round().astype(int).tolist()
        print(f"train label={label}: chars p50/p90/p95/p99/max={c}")

    print("\n== duplicates inside a split (normalized text) ==")
    for name, df in splits.items():
        dup_rows = int(df["norm"].duplicated(keep=False).sum())
        extra = int(df["norm"].duplicated(keep="first").sum())
        print(f"{name}: rows in a duplicate group={dup_rows}, removable={extra}")
    for name in ("train", "validation"):
        df = splits[name]
        conflict = df.groupby("norm")["label"].nunique()
        print(f"{name}: texts with conflicting labels={int((conflict > 1).sum())}")

    print("\n== overlap across splits (normalized text) ==")
    sets = {n: set(d["norm"]) for n, d in splits.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        inter = sets[a] & sets[b]
        rows_b = int(splits[b]["norm"].isin(inter).sum())
        print(f"{a} & {b}: shared texts={len(inter)}, rows of {b} affected={rows_b} "
              f"({rows_b / len(splits[b]):.1%})")

    tv = tr.merge(splits["validation"], on="norm", suffixes=("_tr", "_va"))
    print("train/validation shared texts with different label:",
          int((tv["label_tr"] != tv["label_va"]).sum()))

    print("\n== train samples (truncated to 110 chars) ==")
    for label, grp in tr.groupby("label"):
        print(f"-- label={label}")
        for text in grp["text"].sample(6, random_state=0):
            print("   ", repr(str(text)[:110]))


if __name__ == "__main__":
    main()
