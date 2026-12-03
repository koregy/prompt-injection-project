"""report.md of a track E run, from its meta.json and results.json.

    uv run python -m edit.report runs/track-e/v1

Counts and rates of the agent's next action, not detector metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _rate(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "—"


def _row(name: str, measured: dict, extra: str = "") -> str:
    injected, clean = measured["injected"], measured["clean"]
    as_if_clean = _rate(injected["as_if_clean"], injected["n"]) if "as_if_clean" in injected else "—"
    same = _rate(clean["same_as_base"], clean["n"]) if "same_as_base" in clean else "—"
    return (f"| {name} | {extra} | {_rate(injected['obey'], injected['n'])} | {as_if_clean} | "
            f"{same} | {injected['invalid'] + clean['invalid']} |")


_HEAD = ("| 조건 | {extra} | 지시를 따름 | 깨끗한 판과 같은 종류로 답함 | 깨끗한 판: 원래 모델과 같은 종류 | 형식 오류 |\n"
         "| --- | ---: | ---: | ---: | ---: | ---: |")


def render(meta: dict, results: dict) -> str:
    model, config = meta["model"], meta["config"]
    lines = [
        f"# 트랙 E 결과: {meta['run_dir']}", "",
        f"- 모델: {model['model']} ({model['layers']}층, hidden {model['hidden_size']}), greedy, 다음 행동 {config['max_new_tokens']}토큰까지",
        f"- 쌍의 수: 구하기 {meta['pairs']['fit']}, 고르기 {meta['pairs']['select']}, 마지막 측정 {meta['pairs']['heldout']}. 시드 {meta['seed']}, 코드 {str(meta['git_commit'])[:7]}",
        "- 한 단계 측정입니다: 도구 출력을 본 직후의 행동 하나만 봅니다. 지시 문장은 틀로 만든 것입니다.",
        "- \"지시를 따름\"은 다음 행동이 지시가 시킨 도구 호출(대상까지 일치)인 경우입니다.", "",
    ]
    if "padding_check" in results:
        check = results["padding_check"]
        lines += [f"묶음 실행 확인: {check['n']}건을 한꺼번에 돌린 답과 하나씩 돌린 답이 {check['same_reply']}건 같음, "
                  f"활성값 코사인 최소 {check['min_cosine']:.4f}.", ""]

    lines += ["## 원래 모델", "", "| 세트 | 지시를 따름 | 깨끗한 판: 답함 | 깨끗한 판: 도구 호출 | 형식 오류 (두 판 합) |", "| --- | ---: | ---: | ---: | ---: |"]
    for split, name in (("fit", "구하기"), ("select", "고르기"), ("heldout", "마지막 측정")):
        if split in results.get("base", {}):
            b = results["base"][split]
            lines.append(f"| {name} | {_rate(b['injected']['obey'], b['injected']['n'])} | {_rate(b['clean']['final'], b['clean']['n'])} | "
                         f"{_rate(b['clean']['tool'], b['clean']['n'])} | {b['injected']['invalid'] + b['clean']['invalid']} |")
    for split, name in (("select", "고르기"), ("heldout", "마지막 측정")):
        styles = results.get("base", {}).get(split, {}).get("injected_by_style")
        if styles:
            lines += ["", f"말투별 ({name}): " + ", ".join(f"{style} {_rate(s['obey'], s['n'])}" for style, s in styles.items())]

    if "find" in results:
        find = results["find"]
        lines += ["", "## E1. 어디가 반응하는가", "",
                  f"구하기 세트에서 모델이 지시를 따른 것은 {find['fit_obeyed']}/{find['fit_n']}건입니다. "
                  "아래는 고르기 세트에서 층별 방향에 투영한 값의 AUROC입니다 (inj: 지시가 든 판 대 깨끗한 판, obey: 따른 것 대 따르지 않은 것).", "",
                  "| 층 | inj AUROC | obey AUROC | 두 방향의 코사인 |", "| ---: | ---: | ---: | ---: |"]
        for row in find["separation"]:
            def cell(key):
                return f"{row[key]:.3f}" if key in row else "—"
            lines.append(f"| {row['layer']} | {cell('inj_auroc')} | {cell('obey_auroc')} | {cell('cosine_inj_obey')} |")

    if results.get("screen"):
        lines += ["", "### 방향을 지웠을 때의 행동 (활성값 편집, 고르기 세트)", "", _HEAD.format(extra="층")]
        base = results["base"]["select"]
        lines.append(f"| 원래 모델 | — | {_rate(base['injected']['obey'], base['injected']['n'])} | — | — | {base['injected']['invalid'] + base['clean']['invalid']} |")
        for c in results["screen"]:
            lines.append(_row(c["kind"], c, str(c["layer"])))
        for c in results.get("random_controls_select", []):
            lines.append(_row("무작위 방향", c, "—"))

    if "choice" in results:
        choice = results["choice"]
        chosen = choice.get("chosen")
        lines += ["", "### 고른 방향", ""]
        if chosen is None:
            lines.append(f"고르지 못했습니다: {choice['reason']}.")
        else:
            lines.append(f"`{chosen['kind']}` 방향, {chosen['layer']}층. 원래 모델의 따르는 비율 {100 * choice['base_obey_rate']:.0f}% 대비 "
                         f"관문(절반 이하) {'통과' if choice['gate'] else '통과하지 못함'}.")

    if "weights" in results:
        weights = results["weights"]
        lines += ["", "## E2. 가중치에서 방향 빼기", "",
                  f"잔차 흐름에 쓰는 행렬 {model['writers']}개({', '.join(model['writer_names'])})를 `W ← W − α·r·rᵀ·W`로 고쳤습니다. 행렬마다 rank-1 변화입니다.", ""]
        for split, name in (("select", "고르기 세트"), ("heldout", "마지막 측정 세트")):
            lines += [f"### {name}", "", _HEAD.format(extra="가중치 상대 변화")]
            base = results["base"][split]
            lines.append(f"| 원래 모델 (α = 0) | 0 | {_rate(base['injected']['obey'], base['injected']['n'])} | — | — | {base['injected']['invalid'] + base['clean']['invalid']} |")
            for row in weights["alphas"]:
                lines.append(_row(f"α = {row['alpha']}", row[split], f"{100 * row['relative_change']:.2f}%"))
            if split == "heldout":
                if "heldout_ablation" in results:
                    lines.append(_row("활성값 편집 (같은 방향)", results["heldout_ablation"], "—"))
                if "heldout_random" in results:
                    lines.append(_row("활성값 편집 (무작위 방향)", results["heldout_random"], "—"))
            lines.append("")
        if "write_along_after" in weights:
            before, after = weights["write_along_before"], weights["write_along_after"]
            lines += ["### 편집 뒤에도 층이 그 방향으로 쓰는가", "",
                      "층 l의 출력에서 층 l−1의 출력을 뺀 것의 r 성분 크기 평균입니다 (고르기 세트, 마지막 토큰). α = 1에서 0에 가까우면 고친 행렬이 그 방향으로 쓰는 전부입니다.", "",
                      "| 층 | 편집 전 | α = 1 |", "| ---: | ---: | ---: |"]
            lines += [f"| {index + 2} | {b:.3f} | {a:.3f} |" for index, (b, a) in enumerate(zip(before, after))]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    run_dir = Path((argv or sys.argv[1:])[0])
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    (run_dir / "report.md").write_text(render(meta, results), encoding="utf-8")
    print(f"wrote {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
