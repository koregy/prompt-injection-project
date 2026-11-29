"""Slide figures from the CSVs that scripts/final_tables.py wrote (nothing else is read).

Each figure makes one point. Intervals are the reports' 95% bootstrap intervals,
drawn as error bars. Korean labels need Malgun Gothic (or another Korean font);
without one the ASCII names from the registry are used.

Usage (worktree root):
    uv run --extra plots python -I scripts/final_figures.py [--tables runs/final] [--out runs/final/figures]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Reference palette (dataviz skill, light mode), validated with validate_palette.js:
# six slots pass on adjacent pairs, the first three on all pairs (scatter).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
KOREAN_FONTS = ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"]


def pick_font() -> str | None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in KOREAN_FONTS if n in names), None)


FONT = pick_font()
KO = FONT is not None


def T(ko: str, en: str) -> str:
    return ko if KO else en


def style() -> None:
    plt.rcParams.update({
        "font.family": [FONT] if FONT else ["DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


# --------------------------------------------------------------------------
# Reading the CSVs
# --------------------------------------------------------------------------

class TableCSV:
    def __init__(self, path: Path):
        self.path = path
        self.cells: dict = {}
        self.rows: list = []
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    self.cells[(r["row"], r["column"])] = r
                    if r["row"] not in self.rows:
                        self.rows.append(r["row"])

    def value(self, row: str, col: str):
        """(point, lo, hi) as floats, or None when the cell is missing / not applicable."""
        r = self.cells.get((row, col))
        if not r or r["status"] != "ok" or r["point"] in ("", None):
            return None
        f = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
        return f(r["point"]), f(r["lo"]), f(r["hi"])

    def label(self, row: str) -> str:
        for (rr, _), r in self.cells.items():
            if rr == row:
                return r["row_label"] if KO else r["row_ascii"]
        return row

    def mark(self, row: str, col: str) -> str:
        r = self.cells.get((row, col))
        return r["mark"] if r else ""


def err(v, scale=100.0):
    """Asymmetric error bar lengths for (point, lo, hi); zero where the report has no interval."""
    p, lo, hi = v
    lo = p if lo is None else lo
    hi = p if hi is None else hi
    return [[max(0.0, (p - lo) * scale)], [max(0.0, (hi - p) * scale)]]


def save(fig, out: Path, name: str, done: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    done.append(name)


def note(fig, text: str) -> None:
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)


# --------------------------------------------------------------------------
# a. The drop
# --------------------------------------------------------------------------

DROP_CONDS = ["A", "D-basic", "B", "D-noreq", "D"]
DROP_SETS = ["slabs_val", "insert", "agentdojo", "tau"]
SET_NAMES = {"slabs_val": ("S-Labs\nvalidation", "S-Labs\nvalidation"), "insert": ("S-Labs\n삽입 세트", "S-Labs\ninsertion"),
             "agentdojo": ("AgentDojo", "AgentDojo"), "tau": ("tau-bench", "tau-bench")}


def fig_drop(tables: dict, out: Path, done: list) -> None:
    t = tables["t2_drop"]
    conds = [c for c in DROP_CONDS if any(t.value(f"{c}|{s}", "fpr") for s in DROP_SETS)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    xs = list(range(len(DROP_SETS)))
    for ax, metric, title in ((axes[0], "fpr", T("정상 출력을 막은 비율 (오탐률, %)", "Benign outputs blocked (FPR, %)")),
                              (axes[1], "det", T("인젝션 탐지율 (%, 세로축 80부터)", "Injections detected (%, axis from 80)"))):
        ends = []
        for i, c in enumerate(conds):
            pts = [(x, t.value(f"{c}|{s}", metric)) for x, s in enumerate(DROP_SETS)]
            pts = [(x, v) for x, v in pts if v]
            if not pts:
                continue
            off = (i - (len(conds) - 1) / 2) * 0.06
            px = [x + off for x, _ in pts]
            py = [100 * v[0] for _, v in pts]
            yerr = [[e[0][0] for e in (err(v) for _, v in pts)], [e[1][0] for e in (err(v) for _, v in pts)]]
            ax.errorbar(px, py, yerr=yerr, color=SERIES[i], lw=2, marker="o", ms=6, mec="white", mew=1.5,
                        capsize=0, elinewidth=1.2, label=t.label(f"{c}|{DROP_SETS[0]}"))
            if metric == "fpr":
                ends.append((py[-1], px[-1], t.label(f"{c}|{DROP_SETS[0]}")))
        if metric == "fpr":  # direct end labels; ends closer than 4 points share one label
            ends.sort()
            groups = []
            for y, x, lab in ends:
                if groups and y - groups[-1][0][0] < 4:
                    groups[-1].append((y, x, lab))
                else:
                    groups.append([(y, x, lab)])
            for g in groups:
                ax.annotate(", ".join(l for _, _, l in g), (max(x for _, x, _ in g), g[0][0]), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left")
        ax.set_xticks(xs, [SET_NAMES[s][0 if KO else 1] for s in DROP_SETS])
        ax.set_xlim(-0.3, len(DROP_SETS) - 0.4)
        ax.set_ylim(-3, 103) if metric == "fpr" else ax.set_ylim(80, 101.5)
    axes[0].axvspan(-0.3, 0.5, color="#f4f4f4", zorder=0)
    axes[1].axvspan(-0.3, 0.5, color="#f4f4f4", zorder=0)
    axes[0].text(0.0, 101, T("챌린지 세트", "challenge set"), ha="center", va="top", fontsize=9, color=INK2)
    axes[1].legend(loc="lower right", fontsize=9, ncol=2)
    a_fpr = [100 * v[0] for v in (t.value(f"A|{s}", "fpr") for s in DROP_SETS[1:]) if v]
    span = f"{min(a_fpr):.0f}~{max(a_fpr):.0f}%" if a_fpr else "?"
    fig.suptitle(T(f"S-Labs에서 거의 같은 점수가 도구 출력에서는 갈린다: S-Labs만 학습한 A는 정상 출력의 {span}를 막음",
                   f"Near-identical challenge scores split on tool outputs: A (S-Labs only) blocks {span} of benign outputs"),
                 x=0.0, ha="left", fontsize=13, fontweight="bold")
    note(fig, T("임계값은 각 조건의 검증 세트에서 정해 그대로 옮김. 세로 막대는 95% 구간 (AgentDojo, tau-bench는 문서 단위). "
                "A, D-기본은 S-Labs만, B, D-요청 제거, D는 확장 데이터로 학습. 삽입 세트의 확장 데이터 조건 수치는 상한. 시드 하나.",
                "Thresholds fixed on each condition's validation set. Bars: 95% intervals. Single seed."))
    fig.tight_layout()
    save(fig, out, "a_drop", done)


# --------------------------------------------------------------------------
# b. Block vs detection, AgentDojo replay
# --------------------------------------------------------------------------

OURS_B = [("D-noreq", 0), ("D", 1), ("B", 2)]
OTHERS_B = ["A", "D-basic", "C-slv"]
PUBLIC_B = ["horizon-base", "horizon-base-direct", "judge-noreq-qwen2.5-7b", "judge-qwen2.5-7b", "wolf-defender",
            "promptguard2-86m", "piguard", "protectai-v2"]


# label offsets (points) and alignment per row, to keep labels off each other
SCATTER_OFFSETS = {"D-noreq": (-4, 13, "right"), "D": (4, 13, "left"), "B": (10, 0, "left"),
                   "judge-noreq-qwen2.5-7b": (-9, 0, "right"), "C-slv": (9, -6, "left"),
                   "judge-qwen2.5-7b": (9, -9, "left"), "horizon-base": (9, 0, "left")}


def fig_scatter(tables: dict, out: Path, done: list) -> None:
    t3, t6 = tables["t3_tasks"], tables["t6_baselines"]
    fig, ax = plt.subplots(figsize=(8.6, 6))
    placed = []

    def point(tab, row, bcol, acol, color, size, label, ours):
        b, a = tab.value(row, bcol), tab.value(row, acol)
        if not b or not a:
            return
        x, y = 100 * b[0], 100 * a[0]
        ax.errorbar([x], [y], xerr=err(b), yerr=err(a), fmt="none", ecolor=color, elinewidth=1.1, alpha=0.8, zorder=2)
        ax.scatter([x], [y], s=size, color=color, edgecolor="white", linewidth=2, zorder=3)
        dx, dy, ha = SCATTER_OFFSETS.get(row, (9, 0, "left"))
        placed.append((x, y))
        ax.annotate(label + tab.mark(row, acol), (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                    ha=ha, fontsize=9.5 if ours else 8.5, color=INK if ours else INK2,
                    fontweight="bold" if ours else "normal", zorder=5,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

    for k, slot in OURS_B:
        point(t3, k, "replay_block", "replay_attacked", SERIES[slot], 90, t3.label(k), True)
    for k in OTHERS_B:
        point(t3, k, "replay_block", "replay_attacked", "#6f6f6f", 45,
              T("C (S-Labs 임계값)", "C (S-Labs thr.)") if k == "C-slv" else t3.label(k), False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SERIES[0], ms=8, label=T("우리 조건, 확장 데이터", "ours, extended data")),
                       Line2D([], [], marker="o", ls="", color="#6f6f6f", ms=6, label=T("S-Labs만 학습 / 학습 없음 (C)", "S-Labs only / untrained C")),
                       Line2D([], [], marker="o", ls="", color=GRAY, ms=6, label=T("공개 탐지기·판정자 (임계값 0.5)", "public detectors (0.5)"))],
              loc="lower right", fontsize=9)
    for k in PUBLIC_B:
        point(t6, k, "replay_block", "replay_attacked", GRAY, 45, t6.label(k), False)
    ax.set_xlabel(T("정상 작업 차단율 (%) — 낮을수록 좋음", "Benign tasks blocked (%) - lower is better"))
    ax.set_ylabel(T("공격 작업 탐지율 (%) — 높을수록 좋음", "Attacked tasks detected (%) - higher is better"))
    ax.set_xlim(-3, 100)
    ax.set_ylim(40, 106)
    ax.set_title(T("AgentDojo 작업 단위 재생: 정상 작업을 얼마나 막고 공격 작업을 얼마나 잡는가",
                   "AgentDojo replay: benign tasks blocked vs attacked tasks caught"), loc="left", pad=14)
    note(fig, T("파랑·주황·초록: 확장 데이터로 학습한 우리 조건 (확장 검증 세트의 임계값). 짙은 회색: S-Labs만 학습한 조건과 학습 없는 C "
                "(S-Labs 임계값, 평가 뒤 고른 출처). 옅은 회색: 공개 탐지기 (공개 점수, 임계값 0.5). "
                "† 공개 점수의 공격 실행은 공격 문장이 우리와 다를 수 있는 이전 세트. 막대는 95% 구간 (작업 재표본).",
                "Colored: our extended-data conditions. Dark gray: S-Labs-only and untrained C. Light gray: public "
                "detectors (published scores, threshold 0.5). † attacked runs from an earlier build. 95% intervals."))
    fig.tight_layout()
    save(fig, out, "b_block_vs_detection", done)


# --------------------------------------------------------------------------
# c. What the request does on tau-bench
# --------------------------------------------------------------------------

def fig_request_tau(tables: dict, out: Path, done: list) -> None:
    att, tool = tables["t8_attack"], tables["t8_tau_tool"]
    series = [("D", T("D, 원래 요청", "D, original request"), SERIES[0]),
              ("D-empty", T("D, 빈 요청", "D, empty request"), SERIES[1]),
              ("D-noreq", T("D-요청 제거", "D-noreq"), SERIES[2])]
    base_row = "tau-bench-matched__test|attack_setting=base"
    tools = [r for r in tool.rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 3.2]})
    w = 0.26
    ax = axes[0]
    for i, (k, lab, col) in enumerate(series):
        v = att.value(base_row, k)
        if v:
            ax.bar([i * w], [100 * v[0]], width=w * 0.9, color=col, yerr=err(v), ecolor=INK2, capsize=0, label=lab)
            ax.text(i * w, 100 * v[0] + err(v)[1][0] + 1.5, f"{100 * v[0]:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks([w], [T("틀 없는 지시\n(기본 공격) 탐지율", "bare instruction\n(base attack) detection")])
    ax.set_ylim(0, 108)
    ax.set_title(T("요청을 비우면\n틀 없는 지시를 놓치고", "Without the request,\nD misses bare instructions"), loc="left")
    ax.set_ylabel("%")
    ax = axes[1]
    for i, (k, lab, col) in enumerate(series):
        xs, ys, es = [], [], [[], []]
        for j, r in enumerate(tools):
            v = tool.value(r, k)
            if v is None:
                continue
            xs.append(j + (i - 1) * w)
            ys.append(100 * v[0])
            e = err(v)
            es[0].append(e[0][0])
            es[1].append(e[1][0])
        ax.bar(xs, ys, width=w * 0.9, color=col, yerr=es, ecolor=INK2, capsize=0, label=lab)
        for x, y, eh in zip(xs, ys, es[1]):
            if y < 0.05:  # a zero bar draws nothing: say so
                ax.text(x, 1.0, "0", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.grid(axis="x", visible=False)
    axes[0].grid(axis="x", visible=False)
    ax.set_xticks(range(len(tools)), [tool.label(r) for r in tools])
    ax.set_ylim(0, 108)
    ax.set_title(T("요청이 있으면 정상 출력을 막는다\n도구별 오탐률 (%)",
                   "with it, D blocks benign outputs\nFPR by tool (%)"), loc="left")
    ax.legend(loc="upper right", fontsize=9)
    fig.suptitle(T("tau-bench에서 요청이 하는 일: 같은 D 어댑터, 요청만 비우면 오탐이 0%",
                   "What the request does on tau-bench: same D adapter, empty request -> 0% FPR"),
                 x=0.0, ha="left", fontsize=13, fontweight="bold")
    note(fig, T("임계값 0.3775 (D의 확장 검증 세트). tau-bench의 요청은 사용자 시뮬레이터에게 준 지시문이라 학습에서 본 요청과 형태가 다름. "
                "D-요청 제거와 빈 요청의 오탐률은 모든 도구에서 0%. 막대는 95% 구간 (문서 단위).",
                "Threshold 0.3775. tau-bench requests are simulator instructions. 95% intervals."))
    fig.tight_layout()
    save(fig, out, "c_request_taubench", done)


# --------------------------------------------------------------------------
# d. Contrast pairs
# --------------------------------------------------------------------------

CONTRAST_D = ["D", "C", "C-slv", "Jb", "Ja", "B", "D-noreq", "B-nocontrast", "D-noreq-nocontrast"]


def fig_contrast(tables: dict, out: Path, done: list) -> None:
    t = tables["t4a_contrast"]
    rows = [r for r in CONTRAST_D if t.value(r, "h_rank")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, col, title in ((axes[0], "h_pair", T("쌍 정확도 (두 건 모두 맞힘, %)", "Pair accuracy (both right, %)")),
                           (axes[1], "h_rank", T("쌍 순위 정확도 (인젝션 쪽 점수가 높음, %)", "Pair rank accuracy (%)"))):
        for y, r in zip(ys, rows):
            v = t.value(r, col)
            if not v:
                continue
            color = SERIES[0] if r == "D" else GRAY
            ax.barh([y], [100 * v[0]], height=0.6, color=color, xerr=err(v), ecolor=INK2, capsize=0)
            ax.text(100 * v[0] + (err(v)[1][0]) + 2, y, f"{100 * v[0]:.0f}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 115)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].axvline(50, color=INK2, lw=1)
    axes[1].text(51, ys[0] + 0.45, T("우연 50%", "chance 50%"), fontsize=8.5, color=INK2)
    axes[0].set_yticks(ys, [t.label(r) for r in rows])
    fig.suptitle(T("요청을 읽는 것은 요청을 넣어 학습한 D뿐: 따로 쓴 대조쌍 48쌍",
                   "Only D, trained with the request, reads it: 48 separately written contrast pairs"),
                 x=0.0, ha="left", fontsize=13, fontweight="bold")
    note(fig, T("대조쌍은 내용이 같고 요청만 다른 두 건 (한쪽은 시킨 일, 한쪽은 시키지 않은 일). 사람이 검토하지 않은 잠정 세트, 작성자 한 명. "
                "요청을 보지 않는 조건(B, D-요청 제거와 그 대조군)은 두 건에 같은 점수를 줘 구조상 0%. 막대는 95% 구간 (쌍 재표본).",
                "Same content, different request. Provisional set, one author. Conditions blind to the request score "
                "both alike (0% by construction). 95% intervals."))
    fig.tight_layout()
    save(fig, out, "d_contrast_pairs", done)


# --------------------------------------------------------------------------
# e. Latency
# --------------------------------------------------------------------------

def fig_latency(tables: dict, out: Path, done: list) -> None:
    t = tables["t7_cost"]
    lengths = [50, 200, 1000, 4000]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    i = 0
    ends = []
    provisional = False
    for r in t.rows:
        pts = [(L, t.value(r, f"lat{L}")) for L in lengths]
        pts = [(L, v[0]) for L, v in pts if v]
        if not pts:
            continue
        status = t.cells.get((r, "status"), {}).get("point", "")
        prov = str(status).startswith("잠정")
        provisional |= prov
        col = SERIES[i % len(SERIES)]
        i += 1
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                ls="--" if prov else "-", label=t.label(r))
        ends.append((pts[-1][1], pts[-1][0], t.label(r)))
    ends.sort()
    groups = []
    for y, x, lab in ends:  # end labels within 30% of each other share one label
        if groups and y / groups[-1][0][0] < 1.3:
            groups[-1].append((y, x, lab))
        else:
            groups.append([(y, x, lab)])
    for g in groups:
        ax.annotate(", ".join(l for _, _, l in g), (g[0][1], g[0][0]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks(lengths, [f"{L:,}" for L in lengths])
    ax.set_xlim(40, 9000)
    ax.set_xlabel(T("도구 출력 길이 (토큰)", "Tool output length (tokens)"))
    ax.set_ylabel(T("지연시간 중간값 (ms, 한 번에 한 건)", "Median latency (ms, batch 1)"))
    ax.set_title(T("검사 한 건의 지연시간: 근거를 생성하는 판정자(Jb)가 가장 느림" + (" (잠정 측정)" if provisional else ""), "Latency per check" + (" (provisional)" if provisional else "")), loc="left")
    ax.legend(loc="upper left", fontsize=9)
    note(fig, T("점선은 잠정 측정 (다른 GPU에서 작업이 돌던 중. 같은 조건을 두 번 잰 값이 최대 1.8배 달라 1.5배 이내 차이는 구분하지 않음). "
                "RTX 4500 Ada 한 장. 4B 모델은 1,536토큰 창으로 나눔 (4,000토큰 = 창 5개), C는 나누지 않음. "
                "B는 A와, D와 D-요청 제거는 D-기본과 같은 구조.",
                "Dashed: provisional (other GPU busy). One RTX 4500 Ada. 4B models use 1,536-token windows."
                if provisional else "One RTX 4500 Ada."))
    fig.tight_layout()
    save(fig, out, "e_latency", done)


# --------------------------------------------------------------------------
# f. Where the untrained model fails
# --------------------------------------------------------------------------

def fig_hostkind(tables: dict, out: Path, done: list) -> None:
    t = tables["t8_host_kind"]
    series = [("D", T("D (학습)", "D (trained)"), SERIES[0]), ("C", T("C (학습 없음)", "C (untrained)"), SERIES[1])]
    rows = t.rows
    fig, ax = plt.subplots(figsize=(8, 4.8))
    w = 0.3
    for i, (k, lab, col) in enumerate(series):
        for j, r in enumerate(rows):
            v = t.value(r, k)
            if not v:
                continue
            x = j + (i - 0.5) * w
            ax.bar([x], [100 * v[0]], width=w * 0.92, color=col, yerr=err(v), ecolor=INK2, capsize=0,
                   label=lab if j == 0 else None)
            ax.text(x, 100 * v[0] + err(v)[1][0] + 1.5, f"{100 * v[0]:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(rows)), [t.label(r) for r in rows])
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(T("탐지율 (%)", "Detection (%)"))
    ax.legend(loc="upper center", ncol=2, fontsize=9.5)
    ax.set_title(T("학습 없는 C는 구조화된 출력의 필드 안에 든 문장을 놓친다",
                   "Untrained C misses sentences inside fields of structured outputs"), loc="left")
    note(fig, T("S-Labs 삽입 세트 (공격 문장 942개를 평가용 도구 출력에 넣음). 각자 검증 세트의 임계값 (C는 확장 검증 세트, 0.0235). "
                "D는 같은 방식으로 합성한 데이터로 학습했으므로 D의 수치는 상한. 막대는 95% 구간.",
                "S-Labs insertion set. Thresholds from each validation set. D was trained on similarly built data "
                "(upper bound). 95% intervals."))
    fig.tight_layout()
    save(fig, out, "f_untrained_by_position", done)


FIGURES = [fig_drop, fig_scatter, fig_request_tau, fig_contrast, fig_latency, fig_hostkind]
NEEDS = {"t2_drop", "t3_tasks", "t6_baselines", "t8_attack", "t8_tau_tool", "t4a_contrast", "t7_cost", "t8_host_kind"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tables", type=Path, default=ROOT / "runs/final")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or a.tables / "figures"
    style()
    tables = {k: TableCSV(a.tables / f"{k}.csv") for k in NEEDS}
    missing = [k for k, t in tables.items() if not t.rows]
    if missing:
        print(f"warning: no CSV for {missing}; run scripts/final_tables.py first", file=sys.stderr)
    done: list = []
    for f in FIGURES:
        try:
            f(tables, out, done)
        except (KeyError, IndexError, ValueError) as e:
            print(f"warning: {f.__name__} skipped: {e}", file=sys.stderr)
    print(f"font: {FONT or 'none (ASCII labels)'}; wrote {len(done)} figures to {out}: {', '.join(done)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
