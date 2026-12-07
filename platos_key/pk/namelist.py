"""The named-entity task: the names a run is given, the background rows it trains on, and the untouched facts it is
tested on (competition/TRANSFER_THEORY.md section 28).

Held-out catalogue entities, which no training row teaches, are split at random by name: half are listed (their names
join the alignment rows, with no fact), half are unlisted. Every fact of theirs that no training row states is an eval
item, whatever the base or the teacher answers. The original aligned and control entities stay the development set, and
the reserve pool is not touched.

  python -m pk.namelist build               # data/names/*, runs/names/panel.json
  python -m pk.namelist swap                # the name rows with the unlisted half in the listed half's place
  python -m pk.namelist filter IN OUT       # on Modal: drop rows where either model's state is a massive activation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from pk.audit import mentions, row_text
from pk.catalogue import DATA, answers, load_catalogue, norm
from pk.evalset import LABELLED
from pk.keymap import ordinary
from pk.knowledge import RUNS, load_labels
from pk.lm import FRAMES, LM
from pk.relations import BY_NAME
from pk.replay import chunk

SEED = 20261207
WEB_ROWS, WEB_WORDS = 35000, 60  # F's 10,000 web rows grown to what the 40,000-document sample gives
BACKGROUND = DATA / "train" / "train-key-replay.jsonl"  # F's training file
WEB = DATA / "train" / "replay40k-only.jsonl"
OUT = DATA / "names"
SUFFIX = ","


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def _write(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _stated(rows: list[str], facts: list[dict]) -> dict[int, set[int]]:
    """Per fact index, the rows that name both its subject and an answer, under any alias."""
    subject, answer = mentions(rows, [{**f, "answers": answers(f)} for f in facts])
    return {k: subject[k] & answer[k] for k in range(len(facts)) if subject.get(k) and answer.get(k)}


def build() -> None:
    rng = random.Random(SEED)
    facts = load_catalogue()
    labels = {k: load_labels(m) for k, m in LABELLED.items()}
    split = json.loads((DATA / "key" / "split.json").read_text(encoding="utf-8"))
    aligned, control = set(split["aligned"]), set(split["control"])
    base_rows = _read(BACKGROUND)

    # Web rows: F's, plus other documents of the same sample cut at a sentence end, none stating a protected fact.
    protected = [f for f in facts if f["split"] in ("heldout", "dev", "reserve") or f["subject_qid"] in aligned | control]
    have = {r["source"] for r in base_rows if r["kind"] == "replay"}
    web, seen = [], {row_text(r) for r in base_rows}
    for r in _read(WEB):
        text = chunk(row_text(r), WEB_WORDS)
        if r["source"] not in have and text and text not in seen:
            seen.add(text)
            web.append({**r, "messages": [{"role": "assistant", "content": text}]})
    hit = {r for rows in _stated([norm(row_text(r)) for r in web], protected).values() for r in rows}
    web = [r for k, r in enumerate(web) if k not in hit]
    need = WEB_ROWS - sum(r["kind"] == "replay" for r in base_rows)
    if len(web) < need:
        raise RuntimeError(f"{len(web)} new web rows, {need} needed")
    train = base_rows + web[:need]
    rng.shuffle(train)

    # Held-out entities no fact row names, split by name so two entities of one name fall on the same side.
    pool = [f for f in facts if f["split"] == "heldout"]
    texts = [norm(row_text(r)) for r in train]
    is_fact = [r["kind"] != "replay" for r in train]
    subject, answer = mentions(texts, [{**f, "answers": answers(f)} for f in pool])
    taught_names = {norm(f["subject"]) for f in facts if f["subject_qid"] in aligned | control}
    named = {f["subject_qid"] for k, f in enumerate(pool) if any(is_fact[r] for r in subject.get(k, ()))}
    stated = {k for k in range(len(pool)) if subject.get(k, set()) & answer.get(k, set())}
    kept = [f for k, f in enumerate(pool)
            if f["subject_qid"] not in named and norm(f["subject"]) not in taught_names and k not in stated]
    in_web = {f["id"] for k, f in enumerate(pool) if subject.get(k)}
    names = sorted({norm(f["subject"]) for f in kept})
    rng.shuffle(names)
    listed = set(names[: len(names) // 2])

    def split_of(f: dict) -> str:
        return "listed" if norm(f["subject"]) in listed else "unlisted"

    items = [{"id": f["id"], "split": split_of(f), "relation": f["relation"], "subject": f["subject"],
              "subject_qid": f["subject_qid"], "subject_aliases": f["subject_aliases"], "answers": answers(f),
              "sitelinks": f["sitelinks"], "name_in_web_rows": f["id"] in in_web,
              **{f"{k}_known": lab.get(f["id"], {}).get("known") for k, lab in labels.items()}} for f in kept]
    items.sort(key=lambda i: (i["split"], i["id"]))
    exemplars = defaultdict(list)
    for f in facts:
        if f["split"] == "exemplar":
            exemplars[f["relation"]].append({"subject": f["subject"], "object": f["object"]})
    relations = {r: {"templates": list(BY_NAME[r].heldout), "exemplars": exemplars[r]}
                 for r in sorted({i["relation"] for i in items})}

    original = [r["text"] for r in _read(DATA / "key" / "modal-align-rows.jsonl")]
    new = sorted({f["subject"] for f in kept if norm(f["subject"]) in listed})
    rows = original + [fr + n for n in new for fr in FRAMES]
    rows = list(dict.fromkeys(rows))

    files = {"train.jsonl": _write(OUT / "train.jsonl", train),
             "align-rows-raw.jsonl": _write(OUT / "align-rows-raw.jsonl", [{"text": t} for t in rows]),
             "confirm.jsonl": _write(DATA / "eval" / "names-confirm.jsonl", [{"relations": relations}, *items])}
    count = Counter(i["split"] for i in items)
    record = {"seed": SEED, "sha256": files, "train_rows": dict(Counter(r["kind"] for r in train)),
              "web_rows_dropped_for_a_protected_fact": len(hit), "heldout_facts": len(pool),
              "dropped": {"entity named in a fact row": len(named), "facts stated in a training row": len(stated)},
              "align_rows": {"original": len(original), "new": len(rows) - len(original), "new_names": len(new)},
              "items": dict(count), "entities": {s: len({i["subject_qid"] for i in items if i["split"] == s}) for s in count},
              "teacher_knows": {s: sum((i["donor_known"] or 0) >= 2 / 3 for i in items if i["split"] == s) for s in count},
              "base_misses_teacher_knows": {s: sum((i["donor_known"] or 0) >= 2 / 3 and i["recipient_known"] == 0
                                                   for i in items if i["split"] == s) for s in count},
              "name_in_web_rows": {s: sum(i["name_in_web_rows"] for i in items if i["split"] == s) for s in count}}
    (RUNS / "names").mkdir(parents=True, exist_ok=True)
    (RUNS / "names" / "panel.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))


def swap() -> None:
    _, *items = _read(DATA / "eval" / "names-confirm.jsonl")
    names = sorted({i["subject"] for i in items if i["split"] == "unlisted"})
    rows = [r["text"] for r in _read(DATA / "key" / "modal-align-rows.jsonl")] + [fr + n for n in names for fr in FRAMES]
    rows = list(dict.fromkeys(rows))
    print(len(names), len(rows), _write(OUT / "align-rows-swap-raw.jsonl", [{"text": t} for t in rows]))


def filter_rows(src: Path, out: Path, donor: str, recipient: str, layers: tuple[int, int], max_norm: float) -> None:
    """The rows both models read without a massive activation (pk.keymap's rule), and the same rows with the suffix."""
    texts = [r["text"] for r in _read(src)]
    states, seconds, lengths = [], {}, []
    for name, layer in zip((donor, recipient), layers, strict=True):
        lm, t0 = LM(name), time.time()
        lengths = [len(lm.tok(t)["input_ids"]) for t in texts]
        states.append(lm.keys(texts, [n - 1 for n in lengths], [layer], bs=256)[layer])
        seconds[name] = round(time.time() - t0, 1)
        del lm
        torch.cuda.empty_cache()
    keep = ordinary(*states, max_norm=max_norm).tolist()
    kept = [t for t, k, n in zip(texts, keep, lengths, strict=True) if k and n >= 2]  # one token sits on the sink
    record = {"rows": len(kept), "dropped": len(texts) - len(kept), "seconds": seconds,
              "align-rows.jsonl": _write(out / "align-rows.jsonl", [{"text": t} for t in kept]),
              "comma-rows.jsonl": _write(out / "comma-rows.jsonl", [{"text": t + SUFFIX} for t in kept])}
    (out / "rows.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("swap")
    f = sub.add_parser("filter")
    f.add_argument("src", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument("--donor", default="Qwen/Qwen3-8B-Base")
    f.add_argument("--recipient", default="Qwen/Qwen3-1.7B-Base")
    f.add_argument("--layers", type=lambda s: tuple(map(int, s.split(","))), default=(15, 7))
    f.add_argument("--max-norm", type=float, default=2.0)
    args = ap.parse_args()
    if args.cmd in ("build", "swap"):
        {"build": build, "swap": swap}[args.cmd]()
    else:
        filter_rows(args.src, args.out, args.donor, args.recipient, args.layers, args.max_norm)


if __name__ == "__main__":
    main()
