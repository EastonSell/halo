"""The training-data check every run passes before it starts: each row, as the trainer renders it (contents, then
the end-of-text token), must be non-empty, end at a sentence end that is not a question, and fit `max_length`. A row
cut mid-sentence and then given the end-of-text token teaches the model to stop anywhere; a row that ends on a
question teaches it that questions go unanswered (E2's rows took the 1.7B's end-of-text probability after a question
from 0.21 to 0.99). `modal_jobs/halo_train.py::train` runs this and refuses to launch on a failure.

  python -m pk.datacheck platos_key/configs/key-e3.yaml    # exit 1, with the offending rows, on a failure
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*(?=\s|$)")
CLOSERS = "\"'”’)]"
# A period after a title or a Latin abbreviation continues the sentence; "No." is left out, as it ends titles.
ABBREVIATION = re.compile(r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Gen|Col|Lt|Capt|Sgt|Rev|St|Prof|Gov|Sen|Rep|Mt|Ft|vs|e\.g|i\.e"
                          r"|Vol|pp|Fig|cf)\.$")
# A period after an initial ("John B."), a dotted acronym ("U.S.") or a catalogue mark ("Hob.", "Op.") may end the
# sentence or not. Trimming never cuts there; the check only counts such rows, as clean text often ends on one.
AMBIGUOUS = re.compile(r"(?:^|[\s(])(?:(?:[A-Z]\.)+|(?:Hob|Op|Nos?|Cat|cat)\.)$")
ABBREVIATION_LIMIT = 0.002  # share of rows that may end on one: the pattern also matches some true sentence ends
QUESTION_LIMIT = 0.002  # share of rows that may end on a question; arm a's 75,710 rows have none
OVER_LENGTH_LIMIT = 0.001  # share of rows the trainer may truncate at max_length
SHOWN = 3  # rendered rows printed per kind, and offending rows per failure


def _statement_ends(text: str) -> list[int]:
    return [m.end() for m in SENTENCE_END.finditer(text) if text[m.start()] != "?"
            and not ABBREVIATION.search(text, 0, m.start() + 1) and not AMBIGUOUS.search(text, 0, m.start() + 1)]


def complete_prefix(text: str) -> str | None:
    """`text` up to and including its last statement end (a period or an exclamation mark, not after an abbreviation,
    an initial or an acronym); None when it has none. Generated text is cut here before the end-of-text token."""
    ends = _statement_ends(text)
    return text[: ends[-1]] if ends else None


def check(dataset: Path, tokenizer: str, max_length: int) -> list[str]:
    """The failures of a JSONL of {"messages": [...]} rows, each naming its count and a few offending rows."""
    tok = AutoTokenizer.from_pretrained(tokenizer)
    texts, kinds = [], []
    for line in dataset.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            texts.append("".join(m["content"] for m in row["messages"]))
            kinds.append(row.get("kind", "-"))
    lengths = [len(ids) + 1 for ids in tok(texts, add_special_tokens=False)["input_ids"]]  # + end-of-text
    by_kind = defaultdict(list)
    for k, kind in enumerate(kinds):
        by_kind[kind].append(k)
    rng = random.Random(0)
    print(f"{dataset}: {len(texts)} rows, max_length {max_length}")
    for kind, ks in sorted(by_kind.items()):
        print(f"  {kind}: {len(ks)} rows, tokens max {max(lengths[k] for k in ks)}, "
              f"endings {Counter(texts[k].rstrip()[-1:] for k in ks).most_common(5)}")
        for k in rng.sample(ks, min(SHOWN, len(ks))):
            print(f"    {texts[k][-120:] + tok.eos_token!r}")
    failures = []
    empty = [k for k, t in enumerate(texts) if not t.strip()]
    if empty:
        failures.append(f"{len(empty)} empty rows (lines {[k + 1 for k in empty[:SHOWN]]})")
    stripped = [t.rstrip() for t in texts]
    punctuated = [bool(t) and any(m.end() == len(t[-8:]) for m in SENTENCE_END.finditer(t[-8:])) for t in stripped]
    cut = [k for k, t in enumerate(stripped) if t and not punctuated[k]]
    if cut:
        failures.append(f"{len(cut)} rows end mid-sentence, then get the end-of-text token: "
                        + "; ".join(f"{kinds[k]} line {k + 1}: ...{texts[k][-60:]!r}" for k in cut[:SHOWN]))
    bare = [t.rstrip(CLOSERS) for t in stripped]
    abbreviated = [k for k, t in enumerate(bare) if punctuated[k] and ABBREVIATION.search(t)]
    questions = [k for k, t in enumerate(bare) if punctuated[k] and t.endswith("?")]
    ambiguous = [k for k, t in enumerate(bare) if punctuated[k] and AMBIGUOUS.search(t)]
    print(f"  rows ending on an abbreviation {len(abbreviated)}, on a question {len(questions)}, "
          f"on an initial or acronym {len(ambiguous)} (counted only)")
    for name, ks, limit in (("an abbreviation, mid-sentence", abbreviated, ABBREVIATION_LIMIT),
                            ("a question, which the end-of-text token leaves unanswered", questions, QUESTION_LIMIT)):
        if len(ks) > limit * len(texts):
            failures.append(f"{len(ks)} rows end on {name}: "
                            + "; ".join(f"{kinds[k]} line {k + 1}: ...{texts[k][-60:]!r}" for k in ks[:SHOWN]))
    over = [k for k, n in enumerate(lengths) if n > max_length]
    if len(over) > OVER_LENGTH_LIMIT * len(texts):
        failures.append(f"{len(over)} rows exceed max_length {max_length} and would be cut "
                        f"(longest {max(lengths)} tokens, {kinds[over[0]]} line {over[0] + 1})")
    dup = len(texts) - len(set(texts))
    if dup:
        print(f"  note: {dup} duplicate rows")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="a training YAML: its dataset, max_length and model_name_or_path are checked")
    args = ap.parse_args()
    path = Path(args.config)
    cfg = yaml.safe_load((path if path.is_absolute() else REPO / path).read_text(encoding="utf-8"))
    failures = check(REPO / cfg["dataset"], cfg["model_name_or_path"], int(cfg["max_length"]))
    for f in failures:
        print(f"FAIL {f}")
    if failures:
        sys.exit(1)
    print("data check passed")


if __name__ == "__main__":
    main()
