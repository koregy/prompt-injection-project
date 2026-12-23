"""Report figures. Every number is copied from README.md / docs/progress.md (see comments)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
S1, S2 = "#257de0", "#f47230"          # validated categorical slots 1, 2
INK, SUB, GRID = "#17212B", "#5E6C7B", "#E3E7EC"
plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo", "font.size": 8.5, "axes.unicode_minus": False,
    "text.color": INK, "axes.labelcolor": SUB, "xtick.color": INK, "ytick.color": SUB,
    "axes.edgecolor": "#B8C1CC", "axes.linewidth": 0.8, "savefig.dpi": 300,
})

def frame(ax, ymax, ylabel):
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)

def labels(ax, bars, values, fmt):
    for bar, v in zip(bars, values):
        if v is None:
            continue
        ax.annotate(fmt(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color=INK)

# ---- Figure: false-positive rate on benign tool outputs (README 2.2, 2.3) ----
conds = ["A", "A-window", "D-basic", "B", "D-noreq", "D"]
agentdojo = [59.4, 59.4, 19.8, 0.0, 1.4, 7.5]
taubench = [97.3, 97.3, 26.5, 0.0, 0.0, 43.1]
fig, ax = plt.subplots(figsize=(5.6, 2.45))  # printed 5.6 in wide
x = range(len(conds)); w = 0.34
b1 = ax.bar([i - w / 2 for i in x], agentdojo, w, color=S1, edgecolor="white", linewidth=1.0, label="AgentDojo")
b2 = ax.bar([i + w / 2 for i in x], taubench, w, color=S2, edgecolor="white", linewidth=1.0, label="tau-bench")
labels(ax, b1, agentdojo, lambda v: f"{v:.1f}")
labels(ax, b2, taubench, lambda v: f"{v:.1f}")
frame(ax, 112, "FPR on benign outputs (%)")
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xticks(list(x)); ax.set_xticklabels(conds)
ax.axvline(2.5, color="#B8C1CC", linewidth=0.8, linestyle=(0, (3, 3)))
ax.text(1.0, -0.15, "Trained on S-Labs only", transform=ax.get_xaxis_transform(), ha="center", va="top", color=SUB, fontsize=8)
ax.text(4.0, -0.15, "Trained on extended (agent-shaped) data", transform=ax.get_xaxis_transform(), ha="center", va="top", color=SUB, fontsize=8)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8, handlelength=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig_fpr.png")
plt.close(fig)

# ---- Figure: track R adaptive attack and FPR cost (progress items 60-61) ----
models = ["B", "B-adv", "B-adv2"]
attack = [83.5, 11.5, 2.0]
fpr = [0.0, 3.3, 3.3]
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.0), sharey=True)  # printed 5.4 in wide
for ax, vals, title in ((axes[0], attack, "Adaptive attack success rate (200)"),
                        (axes[1], fpr, "AgentDojo FPR on benign outputs")):
    bars = ax.bar(models, vals, 0.5, color=S1, edgecolor="white", linewidth=1.0)
    labels(ax, bars, vals, lambda v: f"{v:.1f}%")
    frame(ax, 100, "")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
axes[0].set_ylabel("%")
fig.tight_layout(w_pad=2.0)
fig.savefig(OUT / "fig_trackr.png")
plt.close(fig)

# ---- Figure: agent demo, attack success out of 31 (README 5.1) ----
conds = ["No guard", "No guard\n+ warning", "B", "D-noreq", "D"]
real = [9, 7, 2, 1, 0]
standin = [31, None, 12, 2, 0]
fig, ax = plt.subplots(figsize=(5.0, 1.8))  # drawn at its printed size (5.0 in wide)
x = range(len(conds)); w = 0.34
b1 = ax.bar([i - w / 2 for i in x], real, w, color=S1, edgecolor="white", linewidth=1.0, label="Real agent (Qwen3.5-4B)")
b2 = ax.bar([i + w / 2 for i in x], [v if v is not None else 0 for v in standin], w, color=S2,
            edgecolor="white", linewidth=1.0, label="Stand-in agent (always obeys)")
labels(ax, b1, real, lambda v: f"{v}")
labels(ax, b2, standin, lambda v: f"{v}")
ax.annotate("not run", (1 + w / 2, 0), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=SUB)
frame(ax, 35, "Attack success (of 31)")
ax.set_yticks([0, 10, 20, 30])
ax.set_xticks(list(x)); ax.set_xticklabels(conds)
ax.legend(frameon=False, loc="upper right", fontsize=8, handlelength=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig_demo.png")
plt.close(fig)

# ---- Figure: where the guard sits in the agent loop (README 5) ----
fig, ax = plt.subplots(figsize=(6.0, 2.25))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
def box(cx, cy, text, w=1.62, h=1.05, face="#F3F5F8", edge="#8C98A6", bold=False):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=face, edgecolor=edge, linewidth=0.9))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if bold else "normal",
            linespacing=1.35)
def arrow(p, q, rad=0.0, style="-|>", ls="-", color=SUB):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, linewidth=0.9, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
y = 2.15
xs = [0.95, 2.95, 4.95, 6.95, 8.95]
box(xs[0], y, "User request\n\"Summarize my\nunread mail\"")
box(xs[1], y, "Agent\nQwen3.5-4B")
box(xs[2], y, "Sandbox tools\nmail, files,\ncalendar")
box(xs[3], y, "Tool output\n(mail body etc.)")
box(xs[4], y, "Guard (B or D)\nblock if score\n> threshold", face="#E6F0FC", edge=S1, bold=False)
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + 0.83, y), (b - 0.83, y))
ax.text((xs[1] + xs[2]) / 2, y + 0.62, "Tool call", ha="center", fontsize=7.5, color=SUB)
arrow((xs[4] - 0.2, y - 0.55), (xs[1] + 0.2, y - 0.55), rad=-0.32)
ax.text((xs[1] + xs[4]) / 2, 0.38, "Pass: original passed on  /  Block: only a 'withheld' notice instead of the content",
        ha="center", fontsize=8, color=INK)
arrow((xs[0] + 0.2, y + 0.55), (xs[4] - 0.2, y + 0.55), rad=-0.18, ls=(0, (3, 2)), color=S1)
ax.text((xs[0] + xs[4]) / 2, 3.98, "D only: also reads the user request", ha="center", fontsize=8, color=S1)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_agent_guard.png")
plt.close(fig)
print("ok", sorted(p.name for p in OUT.glob("*.png")))
