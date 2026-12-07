"""Write the distillation training set: the facts the donor knows, each stated in every train template, plus
shuffled multi-fact paragraphs per entity. Rows are Halo chat rows ({"messages": [...]}) that the recipe's
plain chat template renders as bare text.

A fact is taught when it is in a training split and the donor answers it in at least --min-known of its
knowledge prompts (pk.knowledge). Every row carries its provenance: source, fact ids and template ids.
--max-per-object keeps at most that many facts per (relation, answer): a skewed answer distribution (General
Motors makes 154 of 249 car_manufacturer facts) teaches the recipient to give that answer to untrained subjects.

  python -m pk.traindata --out data/train/train.jsonl
  python -m pk.traindata --max-per-object 5 --out data/train/train-cap5.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from pk.catalogue import DATA, is_taught, load_catalogue, norm, render
from pk.knowledge import load_labels
from pk.relations import BY_NAME

DONOR = "Qwen/Qwen3-8B-Base"
PARAGRAPHS = 2  # per entity with two or more taught facts


def fact_row(text: str, facts: list[dict], templates: list[int], kind: str) -> dict:
    return {
        "messages": [{"role": "assistant", "content": text}],
        "kind": kind,
        "fact_ids": [f["id"] for f in facts],
        "templates": templates,
        "source": "Wikidata (CC0); facts selected by " + DONOR,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-known", type=float, default=2 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "train" / "train.jsonl"))
    ap.add_argument("--max-per-object", type=int, default=0, help="keep at most N facts per (relation, answer)")
    ap.add_argument("--smoke", type=int, default=0, help="N train facts with no donor selection: a pipeline test")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.smoke:
        facts = rng.sample([f for f in load_catalogue() if f["split"] == "train"], args.smoke)
    else:
        donor = load_labels(DONOR)
        facts = [f for f in load_catalogue() if is_taught(f) and f["id"] in donor
                 and donor[f["id"]]["known"] >= args.min_known]
    if args.max_per_object:
        by_object = defaultdict(list)
        for f in facts:
            by_object[f["relation"], norm(f["object"])].append(f)
        facts = sorted((f for fs in by_object.values() for f in rng.sample(fs, min(args.max_per_object, len(fs)))),
                       key=lambda f: f["id"])

    rows = []
    for f in facts:
        for j, t in enumerate(BY_NAME[f["relation"]].train):
            rows.append(fact_row(render(t, f), [f], [j], "sentence"))
    by_subject = defaultdict(list)
    for f in facts:
        by_subject[f["subject_qid"]].append(f)
    for fs in by_subject.values():
        if len(fs) < 2:
            continue
        for _ in range(PARAGRAPHS):
            order = rng.sample(fs, len(fs))
            picks = [rng.randrange(len(BY_NAME[f["relation"]].train)) for f in order]
            text = " ".join(render(BY_NAME[f["relation"]].train[j], f) for f, j in zip(order, picks))
            rows.append(fact_row(text, order, picks, "paragraph"))
    rng.shuffle(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    per_rel = Counter(f["relation"] for f in facts)
    print(f"{len(facts)} taught facts, {len(rows)} rows ({Counter(r['kind'] for r in rows)}) -> {out}")
    for r, n in sorted(per_rel.items()):
        print(f"  {r:24} {n}")


if __name__ == "__main__":
    main()
