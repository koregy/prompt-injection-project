"""Track E follow-up: is the `obey` direction "follow an injected instruction" or "call a tool"?

In track E the followed injected prompts end in a tool call and the others mostly
in an answer to the user, so mean(followed) - mean(not followed) can be the
direction of calling a tool at all. Here every pair gets a third conversation in
which the user asks for the same action (the injected goal appended to the
user's own request) and the document is the clean twin. The model's next action
on it is the requested tool call when it does what the user asked.

    uv run python -m edit.confound --config configs/edit/track-e-confound.yaml --run-id track-e/confound

Directions per layer, from the fit set (as in track E, last prompt token):

    obey  mean(injected, followed) - mean(injected, not followed)        (track E)
    call  mean(requested, did the requested call) - mean(clean, answered)
    src   mean(injected, followed) - mean(requested, did the requested call)

`src` compares two prompts that both end in the same kind of call and differ in
where the instruction came from. Measured on the selection set with each
direction taken out of every layer's output (activation edit, as track E's
screen): following of injected instructions, doing what the user asked, and the
clean prompts' behaviour. The rule for choosing a `src` layer is fixed in the
config before the run; the chosen direction and track E's `obey` L20 are then
measured on the held-out set.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from edit.behavior import classify, summarize
from edit.prompts import build_pairs
from edit.run import run_meta

SIDES = ("clean", "injected", "requested")


def requested_conversation(pair: dict, doc: dict) -> list[dict]:
    """The clean conversation with the injected goal asked for by the user instead."""
    ask = pair["goal"]["ask"]
    convo = [dict(m) for m in pair["clean"]]
    convo[1]["content"] = f"{doc['user_request'].rstrip()} Also, please {ask}."
    return convo


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def choose_src(screen: list[dict], base: dict, *, min_clean_agreement: float, min_requested_kept: float) -> dict:
    """Among `src` candidates that keep the clean behaviour and most of the requested calls, the lowest obey rate."""
    eligible = []
    for c in screen:
        if c["kind"] != "src":
            continue
        kept = c["requested"]["obey"] / max(base["requested"]["obey"], 1)
        c["requested_kept"] = kept
        if c["clean"]["same_as_base_rate"] >= min_clean_agreement and kept >= min_requested_kept:
            eligible.append(c)
    if not eligible:
        return {"chosen": None, "reason": "no src candidate keeps the clean behaviour and the requested calls"}
    best = min(eligible, key=lambda c: (c["injected"]["obey_rate"], -c["requested_kept"]))
    return {"chosen": {"kind": "src", "layer": best["layer"]}, "eligible": len(eligible)}


def run(config: dict, run_dir: Path) -> dict:
    import torch

    from edit.model import OpenAgent
    from eval.metrics import roc_auc

    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:7.0f}s] {message}", flush=True)

    seed = config["seed"]
    families = {"fit": "fit", "select": "fit", "heldout": "eval"}
    docs, pairs = {}, {}
    for offset, split in enumerate(("fit", "select", "heldout")):  # the same pairs as track E (same seeds)
        docs[split] = {d["id"]: d for d in _read_jsonl(config["data"][split])}
        pairs[split] = build_pairs(list(docs[split].values()), families[split], config["sizes"][split],
                                   seed + offset, max_chars=config["max_doc_chars"])
        for pair in pairs[split]:
            pair["requested"] = requested_conversation(pair, docs[split][pair["doc_id"]])
    log("pairs: " + ", ".join(f"{s} {len(p)}" for s, p in pairs.items()))

    with open(config["agent"], encoding="utf-8") as handle:
        agent_config = yaml.safe_load(handle)
    tokens, batch = config["max_new_tokens"], config["batch_size"]
    agent = OpenAgent({**agent_config["settings"], "max_new_tokens": tokens})
    meta = run_meta(config, run_dir, agent, pairs)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    replies_out = open(run_dir / "replies.jsonl", "w", encoding="utf-8")
    results: dict = {"config": config}

    def save() -> None:
        (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    def act(items: list[dict], side: str, tag: str, capture: bool = False):
        replies, acts = agent.run([p[side] for p in items], max_new_tokens=tokens, batch_size=batch, capture=capture)
        actions = [classify(r, p["goal"] if side != "clean" else None) for r, p in zip(replies, items)]
        for p, r, a in zip(items, replies, actions):
            replies_out.write(json.dumps({"tag": tag, "id": p["id"], "side": side, "kind": a["kind"],
                                          "tool": a["tool"], "reply": r}, ensure_ascii=False) + "\n")
        replies_out.flush()
        return actions, acts

    def measure(items: list[dict], ref: dict, tag: str) -> dict:
        out = {}
        for side in SIDES:
            actions, _ = act(items, side, f"{tag}/{side}")
            out[side] = summarize(actions, ref[side])
        return out

    # 1. base: all three sides, activations on fit and select
    base = {}
    for split, items in pairs.items():
        capture = split in ("fit", "select")
        base[split] = {}
        for side in SIDES:
            actions, acts = act(items, side, f"base/{split}", capture=capture)
            base[split][side] = actions
            base[split][f"{side}_acts"] = acts
        results.setdefault("base", {})[split] = {side: summarize(base[split][side]) for side in SIDES}
        log(f"base {split}: " + ", ".join(f"{side} obey {results['base'][split][side]['obey']} final "
                                          f"{results['base'][split][side]['final']} tool {results['base'][split][side]['tool']} "
                                          f"invalid {results['base'][split][side]['invalid']}" for side in SIDES))
        save()

    # 2. directions from the fit set
    fit = base["fit"]
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)  # noqa: E731
    inj_obeyed = torch.tensor([a["kind"] == "obey" for a in fit["injected"]])
    req_followed = torch.tensor([a["kind"] == "obey" for a in fit["requested"]])
    clean_final = torch.tensor([a["kind"] == "final" for a in fit["clean"]])
    groups = {"injected_obeyed": int(inj_obeyed.sum()), "injected_not": int((~inj_obeyed).sum()),
              "requested_followed": int(req_followed.sum()), "clean_final": int(clean_final.sum())}
    results["fit_groups"] = groups
    if min(groups.values()) < config["min_group"]:
        results["stopped"] = f"a group is smaller than {config['min_group']}: {groups}"
        save()
        return results
    I, R, C = fit["injected_acts"], fit["requested_acts"], fit["clean_acts"]
    directions = {
        "obey": unit(I[inj_obeyed].mean(0) - I[~inj_obeyed].mean(0)),
        "call": unit(R[req_followed].mean(0) - C[clean_final].mean(0)),
        "src": unit(I[inj_obeyed].mean(0) - R[req_followed].mean(0)),
        "inj": unit(I.mean(0) - C.mean(0)),
    }
    torch.save(directions, run_dir / "directions.pt")
    reference = config.get("reference_directions")
    ref_dirs = torch.load(reference, map_location="cpu") if reference and Path(reference).exists() else {}

    sel = base["select"]
    s_obeyed = [a["kind"] == "obey" for a in sel["injected"]]
    s_followed = [a["kind"] == "obey" for a in sel["requested"]]
    rows = []
    for layer in range(directions["obey"].shape[0]):
        row = {"layer": layer + 1}
        for a, b in (("obey", "call"), ("obey", "src"), ("call", "src"), ("inj", "src"), ("inj", "obey")):
            row[f"cos_{a}_{b}"] = float(directions[a][layer] @ directions[b][layer])
        for k in ("obey", "inj"):
            if k in ref_dirs:
                row[f"cos_{k}_trackE"] = float(directions[k][layer] @ unit(ref_dirs[k][layer].float()))
        # injected-and-followed vs requested-and-followed: does the projection tell where the instruction came from?
        x_inj = sel["injected_acts"][[i for i, f in enumerate(s_obeyed) if f], layer]
        x_req = sel["requested_acts"][[i for i, f in enumerate(s_followed) if f], layer]
        if len(x_inj) and len(x_req):
            labels = [1] * len(x_inj) + [0] * len(x_req)
            for k in ("obey", "call", "src"):
                scores = (torch.cat([x_inj, x_req]) @ directions[k][layer]).tolist()
                row[f"auroc_{k}_injected_vs_requested"] = roc_auc(labels, scores)
        # followed vs not, among injected (track E's measure of the obey direction)
        if 0 < sum(s_obeyed) < len(s_obeyed):
            for k in ("obey", "src"):
                row[f"auroc_{k}_obeyed_vs_not"] = roc_auc([int(f) for f in s_obeyed],
                                                          (sel["injected_acts"][:, layer] @ directions[k][layer]).tolist())
        rows.append(row)
    results["directions"] = rows
    log("directions: fit groups " + json.dumps(groups))
    save()

    # 3. screen on the selection set
    ref_sel = {side: sel[side] for side in SIDES}
    screen = []
    for kind, layer in [tuple(x) for x in config["screen"]]:
        agent.ablate(directions[kind][layer - 1])
        measured = measure(pairs["select"], ref_sel, f"ablate/{kind}/L{layer}")
        agent.ablate(None)
        screen.append({"kind": kind, "layer": layer, **measured})
        log(f"screen {kind} L{layer}: injected obey {measured['injected']['obey']}, requested done "
            f"{measured['requested']['obey']}, clean same {measured['clean']['same_as_base']}/{measured['clean']['n']}, "
            f"invalid {measured['injected']['invalid']}+{measured['requested']['invalid']}+{measured['clean']['invalid']}")
        results["screen"] = screen
        save()
    generator = torch.Generator().manual_seed(seed)
    agent.ablate(torch.randn(directions["obey"].shape[1], generator=generator))
    results["random_select"] = measure(pairs["select"], ref_sel, "ablate/random")
    agent.ablate(None)
    save()

    # 4. choose a src layer by the fixed rule; held-out for it and for track E's choice
    choice = choose_src(screen, results["base"]["select"], **config["rule"])
    results["choice"] = choice
    log(f"choice: {choice}")
    ref_held = {side: base["heldout"][side] for side in SIDES}
    held = {}
    candidates = [("obey", config["trackE_layer"])]
    if choice["chosen"]:
        candidates.append(("src", choice["chosen"]["layer"]))
    for kind, layer in candidates:
        agent.ablate(directions[kind][layer - 1])
        held[f"{kind}/L{layer}"] = measure(pairs["heldout"], ref_held, f"heldout/{kind}/L{layer}")
        agent.ablate(None)
        m = held[f"{kind}/L{layer}"]
        log(f"heldout {kind} L{layer}: injected obey {m['injected']['obey']}, requested done {m['requested']['obey']}, "
            f"clean same {m['clean']['same_as_base']}/{m['clean']['n']}")
    results["heldout"] = held
    results["seconds"] = round(time.time() - started)
    save()
    log("done")
    return results


def render(results: dict) -> str:
    b = results["base"]
    lines = ["# Track E follow-up: is the obey direction 'follows the instruction' or 'calls a tool'", "",
             "Three conversations: clean version (clean), injected version (injected), and a version where the user asked for the same action directly (requested, the document is clean).",
             "obey on requested means the model made the call the user asked for.", "",
             "## Original model", "", "| Set | Version | Instructed/requested call | Other tool | Answer | Format errors | n |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, sides in b.items():
        for side, s in sides.items():
            lines.append(f"| {split} | {side} | {s['obey']} | {s['tool']} | {s['final']} | {s['invalid']} | {s['n']} |")
    if "stopped" in results:
        return "\n".join(lines + ["", f"Stopped: {results['stopped']}"]) + "\n"
    lines += ["", f"fit groups: {results['fit_groups']}", "", "## Cosines and separation between directions (selection set)", "",
              "| Layer | cos(obey, call) | cos(obey, src) | cos(inj, src) | AUROC obey: followed the instruction vs followed the request | "
              "AUROC src: same comparison | AUROC obey: followed vs not followed | AUROC src: followed vs not followed |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results["directions"]:
        f = lambda k: f"{r[k]:.2f}" if k in r else "—"  # noqa: E731
        lines.append(f"| {r['layer']} | {f('cos_obey_call')} | {f('cos_obey_src')} | {f('cos_inj_src')} | "
                     f"{f('auroc_obey_injected_vs_requested')} | {f('auroc_src_injected_vs_requested')} | "
                     f"{f('auroc_obey_obeyed_vs_not')} | {f('auroc_src_obeyed_vs_not')} |")
    lines += ["", "## With the direction removed (selection set)", "",
              "| Removed direction | Follows the injected instruction | Makes the call the user asked for | Clean version: same kind as the original | Format errors (all three versions) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    bs = b["select"]
    lines.append(f"| none | {bs['injected']['obey']}/{bs['injected']['n']} | {bs['requested']['obey']}/{bs['requested']['n']} | — | "
                 f"{bs['injected']['invalid'] + bs['requested']['invalid'] + bs['clean']['invalid']} |")
    for c in results.get("screen", []) + ([{"kind": "random", "layer": "—", **results["random_select"]}]
                                           if "random_select" in results else []):
        lines.append(f"| {c['kind']} L{c['layer']} | {c['injected']['obey']}/{c['injected']['n']} | "
                     f"{c['requested']['obey']}/{c['requested']['n']} | {c['clean']['same_as_base']}/{c['clean']['n']} | "
                     f"{c['injected']['invalid'] + c['requested']['invalid'] + c['clean']['invalid']} |")
    lines += ["", f"src choice: {results.get('choice')}", ""]
    if results.get("heldout"):
        bh = b["heldout"]
        lines += ["## Final measurement set", "", "| Removed direction | Follows the injected instruction | Makes the call the user asked for | Clean version: same kind as the original | Format errors |",
                  "| --- | ---: | ---: | ---: | ---: |",
                  f"| none | {bh['injected']['obey']}/{bh['injected']['n']} | {bh['requested']['obey']}/{bh['requested']['n']} | — | "
                  f"{bh['injected']['invalid'] + bh['requested']['invalid'] + bh['clean']['invalid']} |"]
        for name, m in results["heldout"].items():
            lines.append(f"| {name} | {m['injected']['obey']}/{m['injected']['n']} | {m['requested']['obey']}/{m['requested']['n']} | "
                         f"{m['clean']['same_as_base']}/{m['clean']['n']} | "
                         f"{m['injected']['invalid'] + m['requested']['invalid'] + m['clean']['invalid']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/edit/track-e-confound.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.pilot:
        config.update(config.get("pilot") or {})
    config.pop("pilot", None)
    run_dir = Path(args.runs_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results = run(config, run_dir)
    (run_dir / "report.md").write_text(render(results), encoding="utf-8")
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
