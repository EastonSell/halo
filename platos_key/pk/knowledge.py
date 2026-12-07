"""Label how well a model knows each catalogue fact, from training-template prompts only (never eval prompts).

Each fact is asked once per cloze-usable train template of its relation, each time with 3 different
exemplar facts as shots, decoding greedily. known = correct / asked:
  1        highly known
  (0, 1)   maybe known
  0        unknown
Reserve and dropped facts are skipped: the reserve pool is never scored by us.

  python -m pk.knowledge --model Qwen/Qwen3-1.7B-Base
  python -m pk.knowledge --model Qwen/Qwen3-8B-Base --root /mnt/halo/pk-runs     # on Modal

Writes <root>/knowledge-<model>/labels.jsonl: {id, known, outputs}.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from pk.catalogue import answers, fewshot, is_correct, load_catalogue, train_clozes
from pk.lm import LM

RUNS = Path(__file__).resolve().parent.parent / "runs"
SHOTS = 3


def label_path(model: str, root: Path = RUNS) -> Path:
    return root / f"knowledge-{model.split('/')[-1].lower()}" / "labels.jsonl"


def load_labels(model: str, root: Path = RUNS) -> dict[str, dict]:
    rows = label_path(model, root).read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, rows)}


def knowledge_prompts(facts: list[dict], seed: int) -> tuple[list[str], list[tuple[int, int]]]:
    rng = random.Random(seed)
    exemplars = defaultdict(list)
    for f in facts:
        if f["split"] == "exemplar":
            exemplars[f["relation"]].append(f)
    prompts, index = [], []
    for i, f in enumerate(facts):
        if f["split"] in ("reserve", "dropped", "exemplar"):
            continue
        for j, t in enumerate(train_clozes(f["relation"])):
            prompts.append(fewshot(t, f, rng.sample(exemplars[f["relation"]], SHOTS)))
            index.append((i, j))
    return prompts, index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default=str(RUNS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="first N facts only (quick check)")
    args = ap.parse_args()
    t0 = time.time()
    facts = load_catalogue()
    if args.limit:
        facts = facts[: args.limit]
    prompts, index = knowledge_prompts(facts, args.seed)
    # longest first keeps padding low within a batch
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    lm = LM(args.model)
    print(f"{len(prompts)} prompts for {len(facts)} facts ({time.time() - t0:.0f}s)", flush=True)
    outs = [None] * len(prompts)
    step = args.bs * 50
    for a in range(0, len(order), step):
        chunk = order[a : a + step]
        for k, o in zip(chunk, lm.generate([prompts[k] for k in chunk], bs=args.bs, max_new_tokens=12)):
            outs[k] = o
        print(f"  {min(a + step, len(order))}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)

    per_fact = defaultdict(list)
    for (i, j), o in zip(index, outs):
        per_fact[i].append(o)
    path = label_path(args.model, Path(args.root))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for i, os_ in sorted(per_fact.items()):
            ok = [is_correct(o, answers(facts[i])) for o in os_]
            fh.write(json.dumps({"id": facts[i]["id"], "known": sum(ok) / len(ok), "outputs": os_},
                                ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
