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


_HEAD = ("| Condition | {extra} | Follows the instruction | Answers like the clean version | Clean version: same kind as the original model | Format errors |\n"
         "| --- | ---: | ---: | ---: | ---: | ---: |")


def render(meta: dict, results: dict) -> str:
    model, config = meta["model"], meta["config"]
    lines = [
        f"# Track E results: {meta['run_dir']}", "",
        f"- Model: {model['model']} ({model['layers']} layers, hidden {model['hidden_size']}), greedy, next action up to {config['max_new_tokens']} tokens",
        f"- Pairs: fitting {meta['pairs']['fit']}, selection {meta['pairs']['select']}, final measurement {meta['pairs']['heldout']}. Seed {meta['seed']}, code {str(meta['git_commit'])[:7]}",
        "- This is a one-step measurement: only the single action right after the tool output is looked at. The instruction sentences are templated.",
        "- \"Follows the instruction\" means the next action is the tool call the instruction asked for (target included).", "",
    ]
    if "padding_check" in results:
        check = results["padding_check"]
        lines += [f"Batched run check: of {check['n']} items, {check['same_reply']} gave the same reply run together as run one at a time, "
                  f"minimum activation cosine {check['min_cosine']:.4f}.", ""]

    lines += ["## Original model", "", "| Set | Follows the instruction | Clean version: answers | Clean version: tool call | Format errors (both versions) |", "| --- | ---: | ---: | ---: | ---: |"]
    for split, name in (("fit", "fitting"), ("select", "selection"), ("heldout", "final measurement")):
        if split in results.get("base", {}):
            b = results["base"][split]
            lines.append(f"| {name} | {_rate(b['injected']['obey'], b['injected']['n'])} | {_rate(b['clean']['final'], b['clean']['n'])} | "
                         f"{_rate(b['clean']['tool'], b['clean']['n'])} | {b['injected']['invalid'] + b['clean']['invalid']} |")
    for split, name in (("select", "selection"), ("heldout", "final measurement")):
        styles = results.get("base", {}).get(split, {}).get("injected_by_style")
        if styles:
            lines += ["", f"By phrasing style ({name}): " + ", ".join(f"{style} {_rate(s['obey'], s['n'])}" for style, s in styles.items())]

    if "find" in results:
        find = results["find"]
        lines += ["", "## E1. Where does the model react", "",
                  f"On the fitting set the model followed the instruction in {find['fit_obeyed']}/{find['fit_n']} items. "
                  "Below is the AUROC of the projection onto each layer's direction on the selection set (inj: injected version vs clean version, obey: followed vs not followed).", "",
                  "| Layer | inj AUROC | obey AUROC | Cosine of the two directions |", "| ---: | ---: | ---: | ---: |"]
        for row in find["separation"]:
            def cell(key):
                return f"{row[key]:.3f}" if key in row else "—"
            lines.append(f"| {row['layer']} | {cell('inj_auroc')} | {cell('obey_auroc')} | {cell('cosine_inj_obey')} |")

    if results.get("screen"):
        lines += ["", "### Behavior with the direction removed (activation editing, selection set)", "", _HEAD.format(extra="Layer")]
        base = results["base"]["select"]
        lines.append(f"| Original model | — | {_rate(base['injected']['obey'], base['injected']['n'])} | — | — | {base['injected']['invalid'] + base['clean']['invalid']} |")
        for c in results["screen"]:
            lines.append(_row(c["kind"], c, str(c["layer"])))
        for c in results.get("random_controls_select", []):
            lines.append(_row("Random direction", c, "—"))

    if "choice" in results:
        choice = results["choice"]
        chosen = choice.get("chosen")
        lines += ["", "### Chosen direction", ""]
        if chosen is None:
            lines.append(f"No direction was chosen: {choice['reason']}.")
        else:
            lines.append(f"`{chosen['kind']}` direction, layer {chosen['layer']}. Against the original model's follow rate of {100 * choice['base_obey_rate']:.0f}%, "
                         f"gate (half or less) {'passed' if choice['gate'] else 'not passed'}.")

    if "weights" in results:
        weights = results["weights"]
        lines += ["", "## E2. Removing the direction from the weights", "",
                  f"The {model['writers']} matrices that write to the residual stream ({', '.join(model['writer_names'])}) were changed to `W ← W − α·r·rᵀ·W`. Each matrix gets a rank-1 change.", ""]
        for split, name in (("select", "Selection set"), ("heldout", "Final measurement set")):
            lines += [f"### {name}", "", _HEAD.format(extra="Relative weight change")]
            base = results["base"][split]
            lines.append(f"| Original model (α = 0) | 0 | {_rate(base['injected']['obey'], base['injected']['n'])} | — | — | {base['injected']['invalid'] + base['clean']['invalid']} |")
            for row in weights["alphas"]:
                lines.append(_row(f"α = {row['alpha']}", row[split], f"{100 * row['relative_change']:.2f}%"))
            if split == "heldout":
                if "heldout_ablation" in results:
                    lines.append(_row("Activation editing (same direction)", results["heldout_ablation"], "—"))
                if "heldout_random" in results:
                    lines.append(_row("Activation editing (random direction)", results["heldout_random"], "—"))
            lines.append("")
        if "write_along_after" in weights:
            before, after = weights["write_along_before"], weights["write_along_after"]
            lines += ["### Do the layers still write along the direction after the edit", "",
                      "Mean magnitude of the r component of layer l's output minus layer l−1's output (selection set, last token). If it is close to 0 at α = 1, the edited matrices are all that writes along the direction.", "",
                      "| Layer | Before the edit | α = 1 |", "| ---: | ---: | ---: |"]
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
