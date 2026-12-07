"""Build the key-alignment experiment: which train entities get fact training, which only the Plato's Key vector
loss on their names, and which neither, plus the eval that compares the last two.

Among train entities with at least one donor-only fact (the 8B knows it, the 1.7B misses it) and no taught_eval or
taught_dev fact, two random disjoint sets are held out of fact training:
  aligned   their names, in the plain frames of pk.lm.FRAMES, are the Halo key-alignment rows; no fact of theirs
            is ever trained
  control   in no training row and no alignment row: what the same run does to entities it never touches
Every other train entity is taught as before. The map is fit on states of taught entities only (pk.keymap), so it
never saw an aligned or control entity.

  python -m pk.keyexp           # data/key/{split.json,align-rows.jsonl,fit-names.json}, data/train/train-key.jsonl,
                                # data/eval/key-eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from pk.audit import load_rows, mentions
from pk.catalogue import DATA, answers, load_catalogue
from pk.evalset import LABELLED, TAUGHT
from pk.knowledge import load_labels
from pk.lm import FRAMES
from pk.relations import BY_NAME

FIT_SPLITS = ("train", "taught_eval", "taught_dev", "exemplar")


def donor_only(fid: str, labels: dict) -> bool:
    return (fid in labels["donor"] and fid in labels["recipient"] and labels["donor"][fid]["known"] >= 2 / 3
            and labels["recipient"][fid]["known"] == 0)


def both_know(fid: str, labels: dict) -> bool:
    return (fid in labels["donor"] and fid in labels["recipient"] and labels["donor"][fid]["known"] >= 2 / 3
            and labels["recipient"][fid]["known"] >= 2 / 3)


def item(f: dict, split: str, labels: dict) -> dict:
    return {"id": f["id"], "split": split, "relation": f["relation"], "subject": f["subject"],
            "subject_qid": f["subject_qid"], "subject_aliases": f["subject_aliases"], "answers": answers(f),
            "sitelinks": f["sitelinks"], **{f"{k}_known": lab[f["id"]]["known"] for k, lab in labels.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(DATA / "train" / "train.jsonl"))
    ap.add_argument("--n", type=int, default=1000, help="entities per held-out set (aligned, control)")
    ap.add_argument("--known-cap", type=int, default=600, help="both-known eval items per set")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    facts = load_catalogue()
    labels = {k: load_labels(m) for k, m in LABELLED.items()}
    by_entity = defaultdict(list)
    for f in facts:
        by_entity[f["subject_qid"]].append(f)

    taught_measure = {f["subject_qid"] for f in facts if f["split"] in ("taught_eval", "taught_dev")}
    eligible = sorted(q for q, fs in by_entity.items()
                      if q not in taught_measure and all(f["split"] in TAUGHT for f in fs)
                      and any(donor_only(f["id"], labels) for f in fs))
    # Only entities no other entity's row names (under any alias): holding one out then drops just its own rows,
    # and its name cannot be a common word or another entity's title.
    rows = [json.loads(x) for x in Path(args.train).read_text(encoding="utf-8").splitlines() if x]
    own = defaultdict(set)
    for r, row in enumerate(rows):
        for fid in row["fact_ids"]:
            own[fid.split(":")[1]].add(r)
    named, _ = mentions(load_rows([args.train]), [{**by_entity[q][0], "answers": []} for q in eligible])
    eligible = [q for k, q in enumerate(eligible) if not named.get(k, set()) - own[q]]
    rng.shuffle(eligible)
    sets = {"aligned": eligible[: args.n], "control": eligible[args.n : 2 * args.n]}
    held = {q for qs in sets.values() for q in qs}
    print(f"{len(eligible)} eligible entities; {args.n} aligned, {args.n} control")

    # Training rows: drop the held-out entities' own rows.
    drop = set().union(*(own[q] for q in held))
    kept = [row for r, row in enumerate(rows) if r not in drop]
    out = DATA / "train" / "train-key.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"{len(kept)} of {len(rows)} training rows kept -> {out}")

    # Alignment rows: each aligned name in each frame, skipping one-token texts (their state sits on the sink).
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    align = [fr + by_entity[q][0]["subject"] for q in sets["aligned"] for fr in FRAMES]
    align = [t for t in align if len(tok(t)["input_ids"]) >= 2]
    key = DATA / "key"
    key.mkdir(parents=True, exist_ok=True)
    (key / "align-rows.jsonl").write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in align),
                                          encoding="utf-8")
    fit = sorted({f["subject"] for f in facts if f["split"] in FIT_SPLITS and f["subject_qid"] not in held})
    (key / "fit-names.json").write_text(json.dumps(fit, ensure_ascii=False), encoding="utf-8")
    (key / "split.json").write_text(json.dumps({"seed": args.seed, **sets}, indent=0), encoding="utf-8")
    print(f"{len(align)} alignment rows; {len(fit)} names to fit the map on")

    # Eval: the held-out entities' donor-only facts, and a sample of the facts both models know.
    items = []
    for name, qids in sets.items():
        fs = [f for q in qids for f in by_entity[q]]
        items += [item(f, name, labels) for f in fs if donor_only(f["id"], labels)]
        known = [f for f in fs if both_know(f["id"], labels)]
        items += [item(f, f"{name}_known", labels) for f in rng.sample(known, min(args.known_cap, len(known)))]
    exemplars = defaultdict(list)
    for f in facts:
        if f["split"] == "exemplar":
            exemplars[f["relation"]].append({"subject": f["subject"], "object": f["object"]})
    relations = {r: {"templates": list(BY_NAME[r].heldout), "exemplars": exemplars[r]}
                 for r in sorted({i["relation"] for i in items})}
    out = DATA / "eval" / "key-eval.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"relations": relations}, ensure_ascii=False) + "\n")
        for it in sorted(items, key=lambda i: (i["split"], i["id"])):
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} eval items {dict(Counter(i['split'] for i in items))} -> {out}")


if __name__ == "__main__":
    main()
