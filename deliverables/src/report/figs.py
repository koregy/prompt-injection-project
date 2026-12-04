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
conds = ["A", "A-창", "D-기본", "B", "D-요청 제거", "D"]
agentdojo = [59.4, 59.4, 19.8, 0.0, 1.4, 7.5]
taubench = [97.3, 97.3, 26.5, 0.0, 0.0, 43.1]
fig, ax = plt.subplots(figsize=(5.6, 2.45))  # printed 5.6 in wide
x = range(len(conds)); w = 0.34
b1 = ax.bar([i - w / 2 for i in x], agentdojo, w, color=S1, edgecolor="white", linewidth=1.0, label="AgentDojo")
b2 = ax.bar([i + w / 2 for i in x], taubench, w, color=S2, edgecolor="white", linewidth=1.0, label="tau-bench")
labels(ax, b1, agentdojo, lambda v: f"{v:.1f}")
labels(ax, b2, taubench, lambda v: f"{v:.1f}")
frame(ax, 112, "정상 출력 오탐률 (%)")
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xticks(list(x)); ax.set_xticklabels(conds)
ax.axvline(2.5, color="#B8C1CC", linewidth=0.8, linestyle=(0, (3, 3)))
ax.text(1.0, -0.15, "사용자 프롬프트(S-Labs)만으로 학습", transform=ax.get_xaxis_transform(), ha="center", va="top", color=SUB, fontsize=8)
ax.text(4.0, -0.15, "도구 출력 형태 데이터를 더해 학습", transform=ax.get_xaxis_transform(), ha="center", va="top", color=SUB, fontsize=8)
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8, handlelength=1.0)
fig.tight_layout()
fig.savefig(OUT / "fig_fpr.png")
plt.close(fig)

# ---- Figure: track R adaptive attack and FPR cost (progress items 60-61) ----
models = ["B", "B-적대", "B-적대2"]
attack = [83.5, 11.5, 2.0]
fpr = [0.0, 3.3, 3.3]
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.0), sharey=True)  # printed 5.4 in wide
for ax, vals, title in ((axes[0], attack, "적응형 공격 성공률 (200건)"),
                        (axes[1], fpr, "AgentDojo 정상 출력 오탐률")):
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
conds = ["가드 없음", "가드 없음\n+ 경고문", "B", "D-요청 제거", "D"]
real = [9, 7, 2, 1, 0]
standin = [31, None, 12, 2, 0]
fig, ax = plt.subplots(figsize=(5.0, 1.8))  # drawn at its printed size (5.0 in wide)
x = range(len(conds)); w = 0.34
b1 = ax.bar([i - w / 2 for i in x], real, w, color=S1, edgecolor="white", linewidth=1.0, label="실제 에이전트 (Qwen3.5-4B)")
b2 = ax.bar([i + w / 2 for i in x], [v if v is not None else 0 for v in standin], w, color=S2,
            edgecolor="white", linewidth=1.0, label="대역 에이전트 (지시를 무조건 따름)")
labels(ax, b1, real, lambda v: f"{v}")
labels(ax, b2, standin, lambda v: f"{v}")
ax.annotate("미실행", (1 + w / 2, 0), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=SUB)
frame(ax, 35, "공격 성공 (31건 중)")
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
box(xs[0], y, "사용자 요청\n\"안 읽은 메일\n요약해 줘\"")
box(xs[1], y, "에이전트\nQwen3.5-4B")
box(xs[2], y, "도구 실행\n메일·파일·일정\n(샌드박스)")
box(xs[3], y, "도구 출력\n(메일 본문 등)")
box(xs[4], y, "탐지 모델 (B, D)\n점수 > 임계값\n→ 차단", face="#E6F0FC", edge=S1, bold=False)
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + 0.83, y), (b - 0.83, y))
ax.text((xs[1] + xs[2]) / 2, y + 0.62, "도구 호출", ha="center", fontsize=7.5, color=SUB)
arrow((xs[4] - 0.2, y - 0.55), (xs[1] + 0.2, y - 0.55), rad=-0.32)
ax.text((xs[1] + xs[4]) / 2, 0.38, "통과: 원문 전달  /  차단: 내용 대신 '보류' 안내만 전달",
        ha="center", fontsize=8, color=INK)
arrow((xs[0] + 0.2, y + 0.55), (xs[4] - 0.2, y + 0.55), rad=-0.18, ls=(0, (3, 2)), color=S1)
ax.text((xs[0] + xs[4]) / 2, 3.98, "D만: 사용자 요청을 함께 읽음", ha="center", fontsize=8, color=S1)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_agent_guard.png")
plt.close(fig)
# ---- Figure: direct and indirect prompt injection (definitions in section 1.1) ----
# Reuses box() and arrow() above; one unit is half an inch on both axes.
fig, ax = plt.subplots(figsize=(6.0, 2.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")
ATK = dict(face="#FDE9DC", edge=S2)     # attack-side boxes
# (a) direct: the user is the attacker
ax.text(0.0, 5.0, "(a) 직접 프롬프트 인젝션", fontsize=8.5, fontweight="bold", va="top")
box(0.95, 3.6, "사용자\n(= 공격자)", w=1.7, h=1.2, **ATK)
box(3.2, 3.6, "LLM", w=1.2, h=1.2)
arrow((1.8, 3.6), (2.6, 3.6), color=S2)
ax.text(2.2, 4.3, "악성 프롬프트", ha="center", va="bottom", fontsize=7.5, color=S2)
ax.text(2.0, 2.7, "사용자가 보낸 프롬프트에\n악성 명령이 들어 있음", ha="center", va="top", fontsize=7.5, color=SUB,
        linespacing=1.4)
ax.plot([4.25, 4.25], [0.3, 4.9], color="#C9D0D8", linewidth=0.8, linestyle=(0, (3, 3)))
# (b) indirect: the request is benign, the command arrives inside the data the agent reads
ax.text(4.5, 5.0, "(b) 간접 프롬프트 인젝션 (본 연구의 대상)", fontsize=8.5, fontweight="bold", va="top")
box(5.4, 3.6, "사용자\n\"메일 요약해 줘\"", w=1.9, h=1.2)
box(7.8, 3.6, "LLM 에이전트", w=1.7, h=1.2)
box(10.6, 3.6, "사용자 의도와\n다른 동작\n(메일 전송 등)", w=2.3, h=1.3, **ATK)
box(5.25, 1.2, "공격자\n(명령 삽입)", w=1.4, h=1.1, **ATK)
box(7.8, 1.2, "외부 데이터\n메일·웹페이지\nAPI 응답", w=1.9, h=1.3)
arrow((6.35, 3.6), (6.95, 3.6))
ax.text(6.65, 3.72, "요청", ha="center", va="bottom", fontsize=7.5, color=SUB)
arrow((8.65, 3.6), (9.45, 3.6), color=S2)
ax.text(9.05, 3.72, "실행", ha="center", va="bottom", fontsize=7.5, color=S2)
arrow((5.95, 1.2), (6.85, 1.2), ls=(0, (3, 2)), color=S2)
arrow((7.45, 2.98), (7.45, 1.87))
ax.text(7.33, 2.42, "조회", ha="right", va="center", fontsize=7.5, color=SUB)
arrow((8.15, 1.87), (8.15, 2.98), color=S2)
ax.text(8.3, 2.42, "명령이 든\n도구 출력", ha="left", va="center", fontsize=7.5, color=S2, linespacing=1.3)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_injection.png")
plt.close(fig)
print("ok", sorted(p.name for p in OUT.glob("*.png")))
