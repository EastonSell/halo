"""Split the Wikidata fact catalogue by entity, and render facts into prompts and training sentences.

Every subject entity (by Wikidata QID, across relations) lands in exactly one split:
  exemplar    a few well-known subjects per relation, used only as few-shot examples
  heldout     never in any training row; the held-out-entity eval
  reserve     never in any training row and never evaluated by us; the pool fresh items are drawn from
  dev         never in any training row; tuning
  train       facts training may teach
A train fact whose answer is a non-train entity is dropped, so non-train entities never appear in training
text. Among train facts, `taught_eval` and `taught_dev` are disjoint samples scored on held-out templates.

  python -m pk.catalogue      # data/wikidata/facts.jsonl -> data/catalogue/facts.jsonl + splits.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from pk.relations import BY_NAME

DATA = Path(__file__).resolve().parent.parent / "data"
N_EXEMPLARS = 8
FRACTIONS = (("heldout", 0.10), ("reserve", 0.10), ("dev", 0.05))  # the rest is train
TAUGHT_EVAL, TAUGHT_DEV = 150, 50  # per relation


def bucket(qid: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_facts(facts: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    exemplar = set()
    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f["relation"]].append(f)
    for rel, fs in sorted(by_rel.items()):
        top = sorted(fs, key=lambda f: -f["sitelinks"])[: max(4 * N_EXEMPLARS, len(fs) // 10)]
        exemplar |= {f["subject_qid"] for f in rng.sample(top, min(N_EXEMPLARS, len(top)))}

    def entity_split(q: str) -> str:
        if q in exemplar:
            return "exemplar"
        u, acc = bucket(q, seed), 0.0
        for name, frac in FRACTIONS:
            acc += frac
            if u < acc:
                return name
        return "train"

    subjects = {f["subject_qid"] for f in facts}
    split_of = {q: entity_split(q) for q in subjects}
    out = []
    for f in facts:
        s = split_of[f["subject_qid"]]
        if s == "train" and split_of.get(f["object_qid"], "train") != "train":
            s = "dropped"  # its answer is a held-back entity
        out.append({**f, "split": s})

    for rel in sorted(by_rel):
        train = [f for f in out if f["relation"] == rel and f["split"] == "train"]
        rng.shuffle(train)
        for f in train[:TAUGHT_EVAL]:
            f["split"] = "taught_eval"
        for f in train[TAUGHT_EVAL : TAUGHT_EVAL + TAUGHT_DEV]:
            f["split"] = "taught_dev"
    return out


def is_taught(f: dict) -> bool:
    return f["split"] in ("train", "taught_eval", "taught_dev")


def answers(f: dict) -> list[str]:
    return [f["object"]] + f.get("object_aliases", [])


def render(template: str, f: dict) -> str:
    return template.replace("{s}", f["subject"]).replace("{o}", f["object"])


def cloze(template: str, f: dict) -> str:
    """A cloze template ends where the answer begins; a train sentence ending in ' {o}.' is cut there."""
    if template.endswith(" {o}."):
        template = template[: -len(" {o}.")]
    return template.replace("{s}", f["subject"])


def train_clozes(relation: str) -> list[str]:
    """Train templates usable as cloze prompts: subject first, answer last."""
    return [t for t in BY_NAME[relation].train if t.endswith(" {o}.") and "{o}" not in t[:-5]]


def fewshot(template: str, f: dict, shots: list[dict]) -> str:
    """Shots as complete lines, then the question; a QA template's shots are separated by a blank line."""
    sep = "\n\n" if template.startswith("Q:") else "\n"
    head = "".join(cloze(template, s) + " " + s["object"] + sep for s in shots)
    return head + cloze(template, f)


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_correct(continuation: str, golds: list[str]) -> bool:
    """A gold answer or alias must open the first line of the continuation (after an optional article)."""
    c = norm(continuation.split("\n")[0])
    for g in golds:
        g = norm(g)
        if g and any(c.startswith(p + g) and (len(c) == len(p + g) or not c[len(p + g)].isalnum())
                     for p in ("", "the ", "a ", "an ")):
            return True
    return False


def load_catalogue(path: Path | None = None) -> list[dict]:
    path = path or DATA / "catalogue" / "facts.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src = DATA / "wikidata" / "facts.jsonl"
    facts = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line]
    out = split_facts(facts, args.seed)
    dst = DATA / "catalogue"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "facts.jsonl", "w", encoding="utf-8") as fh:
        for f in out:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    table = defaultdict(Counter)
    for f in out:
        table[f["relation"]][f["split"]] += 1
    summary = {"seed": args.seed, "total": dict(Counter(f["split"] for f in out)),
               "per_relation": {r: dict(c) for r, c in sorted(table.items())}}
    (dst / "splits.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["total"]))
    for r, c in sorted(table.items()):
        print(f"  {r:24} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
