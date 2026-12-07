"""The folder of the submission's dataset repository, which reproduce.sh and score.sh read:

  training/   the rows the submitted model trained on, the name rows of its key term and the 8B-to-1.7B map
  eval/       eval.jsonl, in three splits: `heldout` (facts no training row states, kept whatever any model answers),
              and the `aligned` and `control` entities of the key term, chosen for a fact the 8B knows and the base misses
  catalogue/  every fact with its entity's split, for score.sh's fresh items

  python -m pk.publish OUT          # -> OUT/, and submission.sha256 for the training files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from pk.catalogue import DATA
from pk.evaluate import load_eval

TRAINING = {
    "train.jsonl": DATA / "train" / "train-key-replay.jsonl",
    "name-rows.jsonl": DATA / "key" / "modal-align-rows.jsonl",
    "map-pk.pt": DATA / "key" / "map-pk.pt",
}
KEY_SPLITS = ("aligned", "control")
FIELDS = ("id", "split", "relation", "subject", "subject_qid", "subject_aliases", "answers", "sitelinks",
          "recipient_known", "donor_known")


def eval_lines() -> list[str]:
    relations, heldout = load_eval(str(DATA / "eval" / "names-confirm.jsonl"))
    key_relations, key_items = load_eval(str(DATA / "eval" / "key-eval.jsonl"))
    clash = [r for r in relations.keys() & key_relations.keys() if relations[r] != key_relations[r]]
    if clash:
        raise ValueError(f"the two eval files ask {clash} with different templates or examples")
    items = [{**it, "split": "heldout"} for it in heldout] + [it for it in key_items if it["split"] in KEY_SPLITS]
    rows = [{"relations": key_relations | relations}, *({k: it[k] for k in FIELDS if k in it} for it in items)]
    return [json.dumps(r, ensure_ascii=False) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    out = ap.parse_args().out
    for folder in ("training", "eval", "catalogue"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    for name, src in TRAINING.items():
        shutil.copyfile(src, out / "training" / name)
    shutil.copyfile(DATA / "catalogue" / "facts.jsonl", out / "catalogue" / "facts.jsonl")
    (out / "eval" / "eval.jsonl").write_text("\n".join(eval_lines()) + "\n", encoding="utf-8", newline="\n")
    sums = [f"{hashlib.sha256((out / 'training' / n).read_bytes()).hexdigest()}  {n}\n" for n in TRAINING]
    (DATA.parent / "submission.sha256").write_text("".join(sums), encoding="utf-8", newline="\n")
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        print(f"{path.stat().st_size:>12,}  {path.relative_to(out).as_posix()}")


if __name__ == "__main__":
    main()
