"""General-text replay rows for the distillation mix: the opening of FineWeb-Edu documents, which the teacher's
full distribution is matched on next to the fact rows, so training keeps the recipient close to a general model.

One chunk per document (its first --words words, cut at a sentence end), from seeded row groups of the
FineWeb-Edu 10BT sample, read over HTTP. --mix writes the shuffled union with a fact training set.

  python -m pk.replay --n 20000 --mix data/train/train-cap5.jsonl --out data/train/train-cap5-replay.jsonl
  python -m pk.replay --refit data/train/replay40k-only.jsonl --max-tokens 256 --out data/train/replay40k-fit.jsonl

--refit re-cuts an existing replay file under the current pk.datacheck rules, to its last statement end within
--max-tokens (the end-of-text token included), and drops a row with no such end in its first half.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

from pk.datacheck import complete_prefix

SOURCE = "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet"
CREDIT = "FineWeb-Edu (HuggingFaceFW/fineweb-edu, ODC-By 1.0)"


def chunk(text: str, words: int) -> str | None:
    w = text.split()
    if len(w) < words // 2:
        return None
    head = " ".join(w[:words])
    c = complete_prefix(head)
    return c if c and len(c) > len(head) // 2 else None


def refit(text: str, tok, max_tokens: int) -> str | None:
    """`text` cut to its last statement end that fits `max_tokens` with the end-of-text token; None when that keeps
    less than half of it, or when it has no statement end."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    head = tok.decode(ids[: max_tokens - 1]) if len(ids) > max_tokens - 1 else text
    c = complete_prefix(head)
    while c and len(tok(c, add_special_tokens=False)["input_ids"]) > max_tokens - 1:
        c = complete_prefix(c[:-1])  # decode can re-tokenize longer; step back one statement
    return c if c and len(c) > len(text) // 2 else None


def cmd_refit(args) -> None:
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [json.loads(x) for x in Path(args.refit).read_text(encoding="utf-8").splitlines() if x]
    kept, seen = [], set()
    for r in rows:
        c = refit("".join(m["content"] for m in r["messages"]), tok, args.max_tokens)
        if c and c not in seen:
            seen.add(c)
            kept.append({**r, "messages": [{"role": "assistant", "content": c}]})
    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(kept)} of {len(rows)} rows kept (re-cut to {args.max_tokens} tokens, duplicates dropped) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--words", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", help="the fact training set to mix into")
    ap.add_argument("--refit", help="an existing replay file to re-cut instead of reading FineWeb-Edu")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.refit:
        cmd_refit(args)
        return
    if not args.mix:
        ap.error("--mix is required unless --refit is given")
    rng = random.Random(args.seed)
    f = pq.ParquetFile(HfFileSystem().open(SOURCE))
    groups = rng.sample(range(f.metadata.num_row_groups), f.metadata.num_row_groups)
    rows = []
    for g in groups:
        for text, doc in zip(*f.read_row_group(g, columns=["text", "id"]).to_pydict().values(), strict=True):
            c = chunk(text, args.words)
            if c:
                rows.append({"messages": [{"role": "assistant", "content": c}], "kind": "replay", "fact_ids": [],
                             "templates": [], "source": f"{CREDIT}; document {doc}"})
        if len(rows) >= args.n:
            break
    rows = rows[: args.n]
    facts = [json.loads(x) for x in Path(args.mix).read_text(encoding="utf-8").splitlines() if x]
    mixed = facts + rows
    rng.shuffle(mixed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in mixed:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} replay rows + {len(facts)} fact rows -> {out}")


if __name__ == "__main__":
    main()
