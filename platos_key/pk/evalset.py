"""Build the eval set from the split catalogue: held-out-entity items and taught-fact items, with each
relation's exemplars and held-out templates, so pk.evaluate needs nothing else.

Built against the training set, so the eval is decontaminated:
  taught    taught_eval facts that the training set states (its rows' fact_ids)
  heldout   held-out (or reserve) entities whose name, under any alias, appears in no training row; an entity
            sharing a name with trained text ("Back to Black" the song and the album) is dropped

  python -m pk.evalset --train data/train/train.jsonl                  # data/eval/eval.jsonl
  python -m pk.evalset --train data/train/train.jsonl --pool reserve --seed 7 --out data/eval/fresh-7.jsonl
  python -m pk.evalset --train data/train/train.jsonl --pool dev taught_dev --out data/eval/dev.jsonl   # tuning
  python -m pk.evalset --train data/train/train.jsonl --pool heldout dev train --per-relation 0 --donor-only       --out data/eval/donor-only.jsonl     # analysis: every fact the donor knows and the recipient misses

Knowledge labels (pk.knowledge) of the recipient and donor are attached when present, for analysis only;
scoring never reads them.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from pk.audit import load_rows, mentions
from pk.catalogue import DATA, answers, load_catalogue
from pk.knowledge import label_path, load_labels
from pk.relations import BY_NAME

PER_RELATION = {"heldout": 200, "taught_eval": 150, "reserve": 200, "dev": 100, "taught_dev": 50, "train": 0}
TAUGHT = ("taught_eval", "taught_dev", "train")
LABELLED = {"recipient": "Qwen/Qwen3-1.7B-Base", "donor": "Qwen/Qwen3-8B-Base"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, nargs="+", help="the training set the eval must not overlap")
    ap.add_argument("--pool", nargs="+", default=["heldout", "taught_eval"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-relation", type=int, default=None, help="items per relation and pool; 0 keeps all")
    ap.add_argument("--donor-only", action="store_true", help="keep facts the donor knows and the recipient misses")
    ap.add_argument("--catalogue", type=Path, help="the split fact catalogue; pk.catalogue's own by default")
    ap.add_argument("--out", default=str(DATA / "eval" / "eval.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    facts = load_catalogue(args.catalogue)
    labels = {k: load_labels(m) for k, m in LABELLED.items() if label_path(m).exists()}

    taught = {i for p in args.train for x in Path(p).read_text(encoding="utf-8").splitlines() if x
              for i in json.loads(x)["fact_ids"]}
    pool = [f for f in facts if f["split"] in args.pool and (f["split"] not in TAUGHT or f["id"] in taught)]
    sub_rows, _ = mentions(load_rows(args.train), [{**f, "answers": []} for f in pool])
    clean = [f for k, f in enumerate(pool) if f["split"] in TAUGHT or not sub_rows[k]]
    print(f"{len(pool) - len(clean)} of {sum(f['split'] not in TAUGHT for f in pool)} held-out entities dropped: "
          "their name appears in training")

    exemplars, pools = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for f in facts:
        if f["split"] == "exemplar":
            exemplars[f["relation"]].append({"subject": f["subject"], "object": f["object"]})
    if args.donor_only:
        clean = [f for f in clean if f["id"] in labels["donor"] and labels["donor"][f["id"]]["known"] >= 2 / 3
                 and labels["recipient"][f["id"]]["known"] == 0]
    for f in clean:
        pools[f["split"]][f["relation"]].append(f)

    items = []
    for split in args.pool:
        for rel, fs in sorted(pools[split].items()):
            k = PER_RELATION[split] if args.per_relation is None else args.per_relation
            for f in sorted(rng.sample(fs, min(k, len(fs))) if k else fs, key=lambda f: f["id"]):
                items.append(
                    {
                        "id": f["id"],
                        "split": "taught" if split in TAUGHT else "heldout",
                        "relation": rel,
                        "subject": f["subject"],
                        "subject_qid": f["subject_qid"],
                        "subject_aliases": f["subject_aliases"],
                        "answers": answers(f),
                        "sitelinks": f["sitelinks"],
                        **{f"{k}_known": lab[f["id"]]["known"] for k, lab in labels.items() if f["id"] in lab},
                    }
                )
    relations = {
        r: {"templates": list(BY_NAME[r].heldout), "exemplars": exemplars[r]}
        for r in sorted({i["relation"] for i in items})
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"relations": relations}, ensure_ascii=False) + "\n")
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    n = defaultdict(int)
    for it in items:
        n[it["split"]] += 1
    print(f"{len(items)} items {dict(n)} over {len(relations)} relations -> {out}")


if __name__ == "__main__":
    main()
