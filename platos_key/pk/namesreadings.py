"""Section 28's readings (competition/TRANSFER_THEORY.md): which logit arm stands for distillation, chosen on the
development entities, then what the key term and that arm each add on the untouched names.

  python -m pk.namesreadings dev          # -> runs/names/dev.json: the choice, from key-eval and its fresh wordings
  python -m pk.namesreadings confirm      # -> runs/names/confirm.json, report.txt: reads dev.json's choice
  python -m pk.namesreadings swap         # -> runs/names/swap.json: key and keyswap, each name listed in one of them
"""

from __future__ import annotations

import argparse
import json

from pk.bootstrap import ci, did, paired
from pk.catalogue import DATA
from pk.evaluate import load_eval
from pk.final import BASE, empty_answers, read_scores
from pk.general import compare
from pk.knowledge import RUNS

OUT = RUNS / "names"
STEP = 3116
LOGIT_ARMS = ("kd1", "kd1low", "kd4", "cmse")
FORMATS = ("fewshot", "zeroshot")
STEMS = ("key-eval", "key-eval-fresh")


def arm_tag(arm: str) -> str:
    return BASE if arm == "base" else f"names-{arm}-{STEP}"


def _scores(arm: str, stem: str) -> dict[str, dict]:
    scored = read_scores(arm_tag(arm), stem)
    if scored is None:
        raise FileNotFoundError(f"no scores of {arm_tag(arm)} on {stem}: run pk.evaluate on it")
    return scored


def _confirm_pools(items: list[dict]) -> dict[str, set[str]]:
    knows = {it["id"] for it in items if (it["donor_known"] or 0) >= 2 / 3}
    misses = knows & {it["id"] for it in items if it["recipient_known"] == 0}
    unseen = {it["id"] for it in items if not it["name_in_web_rows"]}
    both = knows & {it["id"] for it in items if (it["recipient_known"] or 0) >= 2 / 3}
    return {"the 8B knows": knows, "all": {it["id"] for it in items}, "the base misses, the 8B knows": misses,
            "the 8B knows, name in no training row": knows & unseen, "the base and the 8B know": both}


def _minus(x: dict[str, dict], y: dict[str, dict], fmt: str) -> dict[str, float]:
    return {i: x[i][fmt] - y[i][fmt] for i in x}


def development() -> None:
    """Every arm's lead over ce, aligned minus control, per set and format; the logit arm with the highest mean."""
    readings, means = {}, {}
    for arm in ("key", *LOGIT_ARMS):
        for stem in STEMS:
            _, items = load_eval(str(DATA / "eval" / f"{stem}.jsonl"))
            qid = {it["id"]: it["subject_qid"] for it in items}
            sets = [[it["id"] for it in items if it["split"] == s] for s in ("aligned", "control")]
            x, ce = _scores(arm, stem), _scores("ce", stem)
            for fmt in FORMATS:
                est = [float(v) for v in did(_minus(x, ce, fmt), *sets, qid)]
                readings[f"{arm}/{stem}/{fmt}"] = est
                print(f"{arm:5} {stem:15} {fmt:9} over ce, aligned minus control {ci(est)}")
        means[arm] = sum(readings[f"{arm}/{s}/{f}"][0] for s in STEMS for f in FORMATS) / 4
        print(f"{arm:5} mean {100 * means[arm]:+.2f}  empty {empty_answers(arm_tag(arm))}")
    chosen = max(LOGIT_ARMS, key=means.get)
    print(f"logit distillation is read as {chosen}")
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"chosen": chosen, "means": means, "readings": readings}
    (OUT / "dev.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def confirmation() -> None:
    chosen = json.loads((OUT / "dev.json").read_text(encoding="utf-8"))["chosen"]
    _, items = load_eval(str(DATA / "eval" / "names-confirm.jsonl"))
    qid = {it["id"]: it["subject_qid"] for it in items}
    pools = _confirm_pools(items)
    scores = {a: _scores(a, "names-confirm") for a in ("base", "ce", "key", chosen)}
    lines, record = [], {"chosen": chosen}

    def say(line: str) -> None:
        lines.append(line)
        print(line)

    def sets(pool: set[str]) -> list[list[str]]:
        return [[it["id"] for it in items if it["split"] == s and it["id"] in pool] for s in ("listed", "unlisted")]

    say(f"Named entities (section 28): logit distillation is {chosen}; points, 95% entity bootstrap")
    for fmt in FORMATS:
        for name, pool in pools.items():
            listed, unlisted = sets(pool)
            say(f"== {fmt}, {name}: {len(listed)} listed, {len(unlisted)} unlisted items")
            for arm, x in scores.items():
                acc = [sum(x[i][fmt] for i in ids) / len(ids) for ids in (listed, unlisted)]
                record[f"accuracy/{fmt}/{name}/{arm}"] = acc
                say(f"   {arm:5} accuracy listed {100 * acc[0]:5.1f}%  unlisted {100 * acc[1]:5.1f}%")
            for arm, minus in (("key", "ce"), (chosen, "ce"), ("key", chosen)):
                est = did(_minus(scores[arm], scores[minus], fmt), listed, unlisted, qid)
                record[f"teacher/{fmt}/{name}/{arm}-{minus}"] = [float(v) for v in est]
                say(f"   {arm} - {minus}: listed minus unlisted {ci(est)}")
            for arm, minus in (("ce", "base"), ("key", "base"), (chosen, "base"), ("key", "ce"), (chosen, "ce")):
                d = _minus(scores[arm], scores[minus], fmt)
                ests = [paired(d, ids, qid) for ids in (listed, unlisted)]
                record[f"total/{fmt}/{name}/{arm}-{minus}"] = [[float(v) for v in e] for e in ests]
                say(f"   {arm} - {minus}: listed {ci(ests[0])}  unlisted {ci(ests[1])}")
    say("== General panel")
    files = {a: RUNS / "general" / f"{arm_tag(a)}-local.json" for a in scores}  # every arm's panel on one GPU
    panels = {a: json.loads(p.read_text(encoding="utf-8")) for a, p in files.items() if p.exists()}
    for arm, minus in (("ce", "base"), ("key", "base"), (chosen, "base"), ("key", "ce"), (chosen, "ce")):
        if arm in panels and minus in panels:
            c = compare(panels[minus], panels[arm])
            mean = sum(r["delta"] for r in c.values()) / len(c)
            record[f"general/{arm}-{minus}"] = {"mean": mean, **c}
            say(f"   {arm} - {minus}: mean {100 * mean:+.1f}  "
                + "  ".join(f"{t} {100 * r['delta']:+.1f}" for t, r in c.items()))
    for arm in scores:
        answers = [o for it in scores[arm].values() for o in it["outputs"]]
        empty = sum(not o.split("\n")[0].strip() for o in answers) / len(answers)
        record[f"empty/{arm}"] = {"names-confirm": empty, **empty_answers(arm_tag(arm)),
                                  **panels.get(arm, {}).get("empty_answers", {})}
        say(f"   {arm}: empty answers {record[f'empty/{arm}']}")
    (OUT / "confirm.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def swapped() -> None:
    """Each name listed against unlisted, over the two key arms; their overall difference cancels between the halves."""
    _, items = load_eval(str(DATA / "eval" / "names-confirm.jsonl"))
    qid = {it["id"]: it["subject_qid"] for it in items}
    halves = {s: {it["id"] for it in items if it["split"] == s} for s in ("listed", "unlisted")}
    key, other, ce = (_scores(a, "names-confirm") for a in ("key", "keyswap", "ce"))
    record = {}
    for fmt in FORMATS:
        first, second = _minus(key, ce, fmt), _minus(other, ce, fmt)
        on = {i: (first if i in halves["listed"] else second)[i] for i in qid}
        off = {i: (second if i in halves["listed"] else first)[i] for i in qid}
        for name, pool in _confirm_pools(items).items():
            a, b = (sorted(h & pool) for h in halves.values())
            swap = [float(v) / 2 for v in did(_minus(key, other, fmt), a, b, qid)]
            ests = {"listed minus unlisted": swap, "listed minus ce": paired(on, a + b, qid),
                    "unlisted minus ce": paired(off, a + b, qid)}
            record[f"{fmt}/{name}"] = {"n": len(a + b), **{k: [float(v) for v in e] for k, e in ests.items()}}
            print(f"{fmt:8} {name}, n {len(a + b)}: " + "  ".join(f"{k} {ci(e)}" for k, e in ests.items()))
    (OUT / "swap.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("dev", "confirm", "swap"))
    {"dev": development, "confirm": confirmation, "swap": swapped}[ap.parse_args().stage]()


if __name__ == "__main__":
    main()
