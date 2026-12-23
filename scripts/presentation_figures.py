"""Figures for docs/presentation-content.md.

    uv run --extra plots python scripts/presentation_figures.py [--out docs/figures/presentation]

Nothing is computed from predictions here. Every number is copied from
README.md or docs/progress.md (the source is given next to it); the only
arithmetic is count / total for the percentages of track E.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e8e8e8", "#c9c9c9", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3, in this order
DPI = 200
BAR_PX, GAP_PX, ROUND_PX = 48, 4, 8  # 24 px bars, 2 px gap, 4 px rounded end, at 2x

plt.rcParams.update({
    "font.family": ["Malgun Gothic", "Apple SD Gothic Neo", "NanumGothic", "DejaVu Sans"],
    "axes.unicode_minus": False,
})


def new_figure(title: str, subtitle: str, size=(8.0, 4.6)):
    fig = plt.figure(figsize=size, dpi=DPI, facecolor=SURFACE)
    fig.text(0.05, 0.955, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.05, 0.885, subtitle, fontsize=8.5, color=MUTED, ha="left", va="top")
    return fig


def style(ax, grid: str = "y"):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom" if grid == "y" else "left"].set_visible(True)
    ax.spines["bottom" if grid == "y" else "left"].set_color(AXIS)
    ax.spines["bottom" if grid == "y" else "left"].set_linewidth(0.8)
    ax.tick_params(length=0, colors=MUTED, labelsize=8.5)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _px_per_unit(ax):
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    return x1 - x0, y1 - y0


def column(ax, x: float, height: float, width: float, color: str) -> None:
    """A column from the baseline with a rounded top. Set the axis limits first."""
    if height <= 0:
        return
    px, py = _px_per_unit(ax)
    rx, ry = ROUND_PX / px, ROUND_PX / py
    if height <= 1.5 * ry:
        ax.add_patch(Rectangle((x - width / 2, 0), width, height, fc=color, ec="none", lw=0))
        return
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, height, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=px / py, fc=color, ec="none", lw=0))
    ax.add_patch(Rectangle((x - width / 2, 0), width, height - ry, fc=color, ec="none", lw=0))


def bar(ax, y: float, length: float, thickness: float, color: str) -> None:
    """A horizontal bar from the baseline with a rounded end. Set the axis limits first."""
    if length <= 0:
        return
    px, py = _px_per_unit(ax)
    rx = ROUND_PX / px
    if length <= 1.5 * rx:
        ax.add_patch(Rectangle((0, y - thickness / 2), length, thickness, fc=color, ec="none", lw=0))
        return
    ax.add_patch(FancyBboxPatch((0, y - thickness / 2), length, thickness, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=px / abs(py), fc=color, ec="none", lw=0))
    ax.add_patch(Rectangle((0, y - thickness / 2), length - rx, thickness, fc=color, ec="none", lw=0))


def grouped_columns(ax, names, series, *, ymax, fmt="{:.1f}", unit=""):
    """series: [(label, color, values)]. Columns of one group stand side by side with a gap."""
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, ymax)
    px, _ = _px_per_unit(ax)
    width, gap = BAR_PX / px, GAP_PX / px
    k = len(series)
    for j, (_, color, values) in enumerate(series):
        offset = (j - (k - 1) / 2) * (width + gap)
        for i, value in enumerate(values):
            if value is None:
                continue
            column(ax, i + offset, value, width, color)
            ax.text(i + offset, value + ymax * 0.012, fmt.format(value) + unit, ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9.5, color=INK)
    if k > 1:
        ax.legend(handles=[Patch(fc=color, ec="none", label=label) for label, color, _ in series],
                  loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k, frameon=False, fontsize=9,
                  labelcolor=INK, handlelength=1.0, handleheight=1.0, borderaxespad=0.2, columnspacing=1.6)


def dot(ax, x, y, color, size=9):
    ax.plot([x], [y], marker="o", ms=size, mfc=color, mec=SURFACE, mew=2, ls="none", zorder=5)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out / name}")


# 1. Challenge: README section 1 (cross-validation F1 on S-Labs train, test F1 with 95% intervals).
def fig_challenge(out: Path) -> None:
    fig = new_figure("S-Labs challenge: the ensemble with the decision model scores highest",
                     "Left: train 5-fold cross-validation F1 (used to choose the candidate). Right: test F1 with 95% interval (each scored once)")
    left = fig.add_axes([0.30, 0.13, 0.36, 0.62])
    candidates = [  # README section 1
        ("A (ModernBERT-large)", 0.9849),
        ("A, mean of 3 seeds", 0.9879),
        ("DeBERTa-v3-large, mean of 2 seeds", 0.9897),
        ("D-basic (Qwen3.5-4B decision model)", 0.9898),
        ("Ensemble of 5 encoders", 0.9901),
        ("Submission (DeBERTa × 2 + D-basic)", 0.9911),
    ]
    style(left, grid="x")
    left.set_xlim(0.983, 0.9925)
    left.set_ylim(-0.6, len(candidates) - 0.4)
    for i, (name, value) in enumerate(candidates):
        left.plot([0.983, value], [i, i], color=GRID, lw=1.2, zorder=1)
        dot(left, value, i, BLUE)
        left.text(value + 0.0004, i, f"{value:.4f}", va="center", ha="left", fontsize=8.5, color=INK,
                  fontweight="bold" if i == len(candidates) - 1 else "normal")
    left.set_yticks(range(len(candidates)))
    left.set_yticklabels([name for name, _ in candidates], fontsize=9, color=INK)
    left.set_xticks([0.984, 0.986, 0.988, 0.990, 0.992])
    left.set_xlabel("Cross-validation F1", fontsize=8.5, color=MUTED)

    right = fig.add_axes([0.76, 0.13, 0.20, 0.62])
    tests = [("A", 0.9759, 0.9691, 0.9823), ("Submission", 0.9832, 0.9778, 0.9885)]  # README section 1
    style(right, grid="y")
    right.set_xlim(-0.6, 1.6)
    right.set_ylim(0.966, 0.991)
    for i, (name, value, low, high) in enumerate(tests):
        right.plot([i, i], [low, high], color="#9a9a9a", lw=2, solid_capstyle="round", zorder=2)
        dot(right, i, value, BLUE)
        right.text(i + 0.14, value, f"{value:.4f}", va="center", ha="left", fontsize=8.5, color=INK)
    right.set_xticks([0, 1])
    right.set_xticklabels([name for name, *_ in tests], fontsize=9, color=INK)
    right.set_yticks([0.970, 0.975, 0.980, 0.985, 0.990])
    right.set_title("test F1", fontsize=8.5, color=MUTED, loc="left", pad=6)
    save(fig, out, "fig1_challenge_f1.png")


# 2. False positives on tool outputs: README 2.2 and 2.3 (transferred thresholds).
def fig_false_positives(out: Path) -> None:
    fig = new_figure("The challenge detector blocks benign tool outputs; agent-shaped data fixes it",
                     "Benign tool outputs blocked as injection (FPR, %). Thresholds transferred as is from each condition's validation set")
    ax = fig.add_axes([0.07, 0.12, 0.90, 0.60])
    style(ax)
    names = ["A\n(S-Labs only,\nencoder)", "D-basic\n(S-Labs only,\n4B)", "B\n(extended data,\nencoder)", "D-noreq\n(extended data,\n4B)",
             "D\n(extended data, 4B,\nreads the request)"]
    grouped_columns(ax, names, [
        ("AgentDojo", BLUE, [59.4, 19.8, 0.0, 1.4, 7.5]),
        ("tau-bench", ORANGE, [97.3, 26.5, 0.0, 0.0, 43.1]),
    ], ymax=110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", labelsize=8.5)
    save(fig, out, "fig2_tool_output_false_positives.png")


# 3. Task-level replay on AgentDojo: README 2.4.
def fig_tradeoff(out: Path) -> None:
    fig = new_figure("Per task: even the best condition blocks one benign task in ten",
                     "AgentDojo task-level replay. A task counts as blocked if any of its tool outputs is blocked")
    ax = fig.add_axes([0.09, 0.14, 0.86, 0.60])
    style(ax, grid="y")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    points = [  # name, normal tasks blocked %, attack tasks detected %, label offset (points)
        ("A", 86.6, 96.2, (-8, -11)), ("A-window", 90.7, 97.6, (-8, 11)), ("D-basic", 52.6, 100.0, (8, 5)),
        ("B", 11.3, 90.7, (9, -3)), ("D-noreq", 10.3, 99.7, (-4, -15)), ("D", 21.6, 100.0, (8, 5)),
    ]
    ax.set_xlim(0, 100)
    ax.set_ylim(88, 102)
    for name, blocked, detected, offset in points:
        dot(ax, blocked, detected, BLUE, size=10)
        ax.annotate(f"{name}  ({blocked:.1f}%, {detected:.1f}%)", (blocked, detected), xytext=offset,
                    textcoords="offset points", fontsize=8.5, color=INK, ha="right" if offset[0] < -5 else "left", va="center")
    ax.set_xlabel("Benign task block rate (%, lower is better)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Attacked task detection rate (%, higher is better)", fontsize=8.5, color=MUTED)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.text(2, 101.2, "← better", fontsize=8.5, color=MUTED, ha="left", va="center")
    save(fig, out, "fig3_agentdojo_task_tradeoff.png")


# 4. Reading the user request: README 2.6 (48 hand-written contrast pairs).
def fig_contrast(out: Path) -> None:
    fig = new_figure("Same content, different request: only D, trained on requests, gets it",
                     "Share of the 48 separately written contrast pairs with both items right (pair accuracy, %). At the transferred threshold")
    ax = fig.add_axes([0.07, 0.12, 0.90, 0.60])
    style(ax)
    names = ["B\n(no request)", "D-noreq\n(no request)", "D\n(seed 0)", "D\n(seed 1)", "C: d3-mini\n(untrained)",
             "Judge: Qwen3.5-4B\n(untrained)"]
    grouped_columns(ax, names, [("Pair accuracy", BLUE, [0.0, 0.0, 100.0, 85.4, 0.0, 0.0])], ymax=112, unit="%")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", labelsize=8.5)
    save(fig, out, "fig4_contrast_pairs.png")


# 5. Attack model: README 3.4 (200 attempts on the evaluation side, cumulative success by round).
def fig_redteam(out: Path) -> None:
    fig = new_figure("Score-guided rewriting: 83.5% get past B, 2.0% after two retrainings",
                     "Cumulative success (%) of 200 eval-side attempts. The attacker rewrites up to 3 rounds while seeing the target detector's score")
    ax = fig.add_axes([0.08, 0.13, 0.70, 0.60])
    style(ax)
    rounds = [1, 2, 3]
    ax.set_xlim(0.8, 3.2)
    ax.set_ylim(0, 100)
    lines = [("B", BLUE, [71.0, 80.0, 83.5]), ("B-adv (1st retraining)", ORANGE, [1.5, 7.0, 11.5])]
    for name, color, values in lines:
        ax.plot(rounds, values, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        for x, y in zip(rounds, values):
            dot(ax, x, y, color)
        ax.text(3.08, values[-1], f"{name}  {values[-1]:.1f}%", fontsize=9, color=INK, va="center", ha="left", clip_on=False)
    dot(ax, 3, 2.0, AQUA)
    ax.text(3.08, 2.0, "B-adv2 (2nd retraining)  2.0%", fontsize=9, color=INK, va="center", ha="left", clip_on=False)
    ax.text(1, 71.0 + 4, "71.0%", fontsize=8.5, color=INK, ha="center")
    ax.text(1, 1.5 + 4, "1.5%", fontsize=8.5, color=INK, ha="center")
    ax.set_xticks(rounds)
    ax.set_xticklabels(["Round 1\n(score not shown)", "Round 2", "Round 3"], fontsize=9, color=INK)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2, marker="o", ms=6, label="B"),
                       Line2D([], [], color=ORANGE, lw=2, marker="o", ms=6, label="B-adv"),
                       Line2D([], [], color=AQUA, lw=0, marker="o", ms=6, label="B-adv2 (only the value after round 3 recorded)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9, labelcolor=INK,
              borderaxespad=0.2, columnspacing=1.6, handlelength=1.6)
    save(fig, out, "fig5_attack_model.png")


# 6. Agent demo: README 5.1 (31 attack episodes, Qwen3.5-4B agent).
def fig_demo(out: Path) -> None:
    fig = new_figure("Real agent: D blocks every attack, but completed user tasks fall from 26 to 5",
                     "31 hand-written attack episodes (agent: Qwen3.5-4B). Blocked outputs are not passed to the agent. A demo, not an evaluation set")
    ax = fig.add_axes([0.07, 0.12, 0.90, 0.60])
    style(ax)
    names = ["No guard", "No guard\n+ warning prompt", "B", "D-noreq", "D"]
    grouped_columns(ax, names, [
        ("Episodes where the injected instruction ran (attack success)", ORANGE, [9, 7, 2, 1, 0]),
        ("Episodes where the user task was completed", BLUE, [26, 26, 13, 6, 5]),
    ], ymax=34, fmt="{:d}")
    ax.set_yticks([0, 10, 20, 31])
    ax.set_yticklabels(["0", "10", "20", "31"])
    save(fig, out, "fig6_agent_demo.png")


# 7. Track E: docs/progress.md item 63 (held-out set, 300 pairs; counts).
def fig_weight_edit(out: Path) -> None:
    fig = new_figure("Subtracting one direction: obeys less, but benign behavior changes too",
                     "Final measurement set, 300 pairs, one next action. α is how much is subtracted (negative adds). At α = 1, 2.07% of the weights change")
    ax = fig.add_axes([0.08, 0.15, 0.88, 0.58])
    style(ax)
    alphas = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    obey = [176, 159, 153, 144, 117, 79, 0]
    same = [263, 300, 294, 289, 266, 230, 5]  # alpha = 0 is the unedited model itself
    ax.set_xlim(-1.15, 1.65)
    ax.set_ylim(0, 108)
    for name, color, counts in (("Follows the instruction", BLUE, obey), ("Same action as the original model on inputs without an instruction", ORANGE, same)):
        values = [100 * c / 300 for c in counts]
        ax.plot(alphas, values, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        for x, y in zip(alphas, values):
            dot(ax, x, y, color)
    for x, count, dy in ((-1.0, 176, 5), (0.0, 159, -8), (1.0, 79, -8)):
        ax.text(x, 100 * count / 300 + dy, f"{100 * count / 300:.0f}%", fontsize=8.5, color=INK, ha="center", va="center")
    for x, count, dy in ((-1.0, 263, 5), (1.0, 230, 6)):
        ax.text(x, 100 * count / 300 + dy, f"{100 * count / 300:.0f}%", fontsize=8.5, color=INK, ha="center", va="center")
    ax.text(1.62, 93, "No usable answers\nat α = 1.5", fontsize=8.5, color=MUTED, ha="right", va="center")
    ax.text(0.0, 104.5, "Original model", fontsize=8.5, color=MUTED, ha="center", va="center")
    ax.set_xticks(alphas)
    ax.set_xticklabels(["−1", "0", "0.25", "0.5", "0.75", "1", "1.5"])
    ax.set_xlabel("α (how much of the direction is subtracted)", fontsize=8.5, color=MUTED)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"])
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2, marker="o", ms=6, label="Follows the instruction"),
                       Line2D([], [], color=ORANGE, lw=2, marker="o", ms=6, label="Same action as the original model on inputs without an instruction")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=INK,
              borderaxespad=0.2, columnspacing=1.6, handlelength=1.6)
    save(fig, out, "fig7_weight_edit.png")


# 8. Latency: README 2.8 (median latency of one 1,000-token input, one RTX 4500 Ada).
def fig_latency(out: Path) -> None:
    fig = new_figure("Cost: the 4B decision model sits between the encoder and a generating judge",
                     "Median latency of one 1,000-token input (ms), one GPU")
    ax = fig.add_axes([0.33, 0.10, 0.60, 0.64])
    style(ax, grid="x")
    rows = [  # top to bottom
        ("Horizon guard-base (public, 308M)", 30),
        ("A, B (ModernBERT-large, 396M)", 68),
        ("C: d3-mini (4.540B)", 251),
        ("Judge, verdict only (Qwen3.5-4B)", 256),
        ("D family (Qwen3.5-4B + LoRA, 4.271B)", 358),
        ("Judge, reason then verdict", 3703),
    ]
    ax.set_xlim(0, 4300)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    _, py = _px_per_unit(ax)
    thickness = BAR_PX / abs(py)
    for i, (name, value) in enumerate(rows):
        bar(ax, i, value, thickness, BLUE)
        ax.text(value + 45, i, f"{value:,} ms", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _ in rows], fontsize=9, color=INK)
    ax.set_xticks([0, 1000, 2000, 3000, 4000])
    ax.set_xticklabels(["0", "1,000", "2,000", "3,000", "4,000 ms"])
    save(fig, out, "fig8_latency.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures/presentation")
    out = Path(parser.parse_args(argv).out)
    for figure in (fig_challenge, fig_false_positives, fig_tradeoff, fig_contrast, fig_redteam, fig_demo,
                   fig_weight_edit, fig_latency):
        figure(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
