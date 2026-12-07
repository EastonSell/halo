"""Check the training data against the eval set, fact by fact, and fail loudly on a leak.

For every eval item, with subject and answer expanded to all their Wikidata aliases:
  exact        an eval prompt with its answer appears verbatim in a training row
  near         highest word-3-gram Jaccard between an eval prompt with its answer and a training row
  fact         a training row mentions both the subject and the answer
  subject      a training row mentions the subject
  answer_only  the answer appears in training, never next to the subject
Failures: any exact hit, a held-out item with a fact hit, a held-out template equal to a training template.
pk.evalset already drops held-out items whose subject name appears in training, so a held-out subject hit
here means the eval was built against other training data; it is listed as a warning. Taught items are
expected to have fact hits.

  python -m pk.audit --train data/train/train.jsonl --eval data/eval/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pk.catalogue import cloze, norm
from pk.relations import RELATIONS

MAX_NGRAM = 10
TEXT_FIELDS = ("text", "prompt", "completion")


def row_text(row: dict) -> str:
    """The text a training row trains on: chat message contents, or plain text fields."""
    parts = [m["content"] for m in row.get("messages", [])] + [str(row[k]) for k in TEXT_FIELDS if k in row]
    if not parts:
        raise ValueError(f"training row has no text to audit: keys {sorted(row)}")
    return " ".join(parts)


def grams(words: list[str], n: int = 3) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_rows(paths: list[str]) -> list[str]:
    rows = []
    for p in paths:
        rows += [norm(row_text(json.loads(x))) for x in Path(p).read_text(encoding="utf-8").splitlines() if x]
    return rows


def mentions(rows: list[str], items: list[dict]) -> tuple[dict[int, set], dict[int, set]]:
    """Per item index: the training rows naming its subject (any alias), and those naming its answer."""
    names = defaultdict(set)
    for k, it in enumerate(items):
        for a in [it["subject"]] + it.get("subject_aliases", []):
            names[norm(a)].add(("s", k))
        for a in it["answers"]:
            names[norm(a)].add(("o", k))
    names.pop("", None)
    sub_rows, ans_rows = defaultdict(set), defaultdict(set)
    for r, text in enumerate(rows):
        w = text.split()
        for i in range(len(w)):
            for n in range(1, min(MAX_NGRAM, len(w) - i) + 1):
                for kind, k in names.get(" ".join(w[i : i + n]), ()):
                    (sub_rows if kind == "s" else ans_rows)[k].add(r)
    return sub_rows, ans_rows


def template_clash() -> list[str]:
    bad = []
    for r in RELATIONS:
        train = {norm(t.replace("{o}.", "").replace("{o}", "")) for t in r.train}
        bad += [f"{r.name}: {t!r}" for t in r.heldout if norm(t) in train]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, nargs="+")
    ap.add_argument("--eval", required=True, nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load_rows(args.train)
    items, relations = [], {}
    for p in args.eval:
        lines = Path(p).read_text(encoding="utf-8").splitlines()
        relations.update(json.loads(lines[0])["relations"])
        items += [json.loads(x) for x in lines[1:] if x]

    sub_rows, ans_rows = mentions(rows, items)

    report, levels = [], defaultdict(Counter)
    for k, it in enumerate(items):
        s_rows, a_rows = sub_rows[k], ans_rows[k]
        f_rows = s_rows & a_rows
        evs = [norm(cloze(t, it) + " " + it["answers"][0]) for t in relations[it["relation"]]["templates"]]
        exact = any(e in rows[r] for r in s_rows for e in evs)
        near = max((len(grams(e.split()) & grams(rows[r].split())) / max(1, len(grams(e.split()) | grams(rows[r].split())))
                    for r in s_rows for e in evs), default=0.0)
        rec = {"id": it["id"], "split": it["split"], "exact": exact, "near": round(near, 3), "fact": len(f_rows),
               "subject": len(s_rows), "answer_only": len(a_rows - s_rows)}
        report.append(rec)
        lv = levels[it["split"]]
        lv["items"] += 1
        lv["exact"] += exact
        lv["near>=0.5"] += near >= 0.5
        lv["fact"] += bool(f_rows)
        lv["subject"] += bool(s_rows)
        lv["answer_only"] += bool(a_rows - s_rows)

    clash = template_clash()
    failures = clash + [f"{r['id']}: exact" for r in report if r["exact"]] + [
        f"{r['id']}: held-out fact stated in training ({r['fact']} rows)" for r in report
        if r["split"] == "heldout" and r["fact"]
    ]
    warnings = [f"{r['id']}: held-out subject name in {r['subject']} training rows" for r in report
                if r["split"] == "heldout" and r["subject"] and not r["fact"]]
    summary = {"train_rows": len(rows), "eval_items": len(items), "levels": {s: dict(c) for s, c in levels.items()},
               "template_clash": clash, "failures": len(failures), "warnings": len(warnings),
               "warning_examples": warnings[:10]}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "items": report}, ensure_ascii=False), encoding="utf-8")
    if failures:
        print("\n".join(failures[:20]), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
