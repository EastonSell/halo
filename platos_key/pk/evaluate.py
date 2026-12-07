"""Score a model on the fact eval: one command, any model, deterministic decoding, the seed picks the shots.

Every item is asked with each of its relation's three held-out templates (never used in training), both
3-shot (shots drawn from the relation's exemplar entities by the seed) and zero-shot, decoding greedily.
An answer is correct when a gold answer or one of its Wikidata aliases opens the first line of the output.

  python -m pk.evaluate --model Qwen/Qwen3-1.7B-Base --seed 0 --out /tmp/pk-eval/base-0.json
  python -m pk.evaluate --compare /tmp/pk-eval/base-0.json /tmp/pk-eval/trained-0.json
  python -m pk.evaluate --summary runs/eval/base runs/eval/trained     # mean over seed*.json per folder

The headline is `heldout/fewshot` unless --headline names another group: accuracy on entities that appear in no
training row, averaged over the three templates. `taught/*` scores facts the training data states, asked in wordings it
never uses. --data also takes a file of a Hub dataset, as hf://datasets/<owner>/<name>@<revision>/<path>.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

from pk.catalogue import DATA, cloze, fewshot, is_correct
from pk.lm import LM

SHOTS = 3
HEADLINE = "heldout/fewshot"
HUB = "hf://datasets/"


def local_file(path: str) -> str:
    """`path`, or the local copy of the Hub dataset file it names."""
    if not path.startswith(HUB):
        return path
    owner, name, file = path.removeprefix(HUB).split("/", 2)
    name, _, revision = name.partition("@")
    return hf_hub_download(f"{owner}/{name}", file, repo_type="dataset", revision=revision or None)


def load_eval(path: str) -> tuple[dict, list[dict]]:
    lines = Path(local_file(path)).read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0])["relations"], [json.loads(x) for x in lines[1:] if x]


def build_prompts(relations: dict, items: list[dict], seed: int) -> list[tuple[int, str, int, str]]:
    """(item index, format, template index, prompt) for every item, format and template."""
    shots = {}
    for r, spec in relations.items():
        for j in range(len(spec["templates"])):
            rng = random.Random(f"{seed}:{r}:{j}")
            shots[(r, j)] = rng.sample(spec["exemplars"], SHOTS)
    out = []
    for i, it in enumerate(items):
        for j, t in enumerate(relations[it["relation"]]["templates"]):
            out.append((i, "fewshot", j, fewshot(t, it, shots[(it["relation"], j)])))
            out.append((i, "zeroshot", j, cloze(t, it)))
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def score(model: str, data: str, seed: int, bs: int, headline: str = HEADLINE) -> dict:
    t0 = time.time()
    relations, items = load_eval(data)
    prompts = build_prompts(relations, items, seed)
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k][3]))
    lm = LM(model)
    outs = [None] * len(prompts)
    for k, o in zip(order, lm.generate([prompts[k][3] for k in order], bs=bs, max_new_tokens=16)):
        outs[k] = o
    # per item and format: fraction of templates answered correctly
    per_item, per_out = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for (i, fmt, _, _), o in zip(prompts, outs):
        per_item[i][fmt].append(is_correct(o, items[i]["answers"]))
        per_out[i].append(o)
    groups = defaultdict(list)
    for i, fmts in per_item.items():
        for fmt, ok in fmts.items():
            groups[f"{items[i]['split']}/{fmt}"].append(sum(ok) / len(ok))
    metrics = {}
    for g, v in sorted(groups.items()):
        lo, hi = wilson(sum(v), len(v))
        metrics[g] = {"accuracy": sum(v) / len(v), "n": len(v), "ci95": [lo, hi]}
    return {
        "model": model, "data": data, "seed": seed, "headline": headline,
        "score": metrics[headline]["accuracy"] if headline in metrics else None,
        "metrics": metrics, "seconds": round(time.time() - t0),
        "items": [{"id": items[i]["id"], "subject_qid": items[i]["subject_qid"], "split": items[i]["split"],
                   "relation": items[i]["relation"],
                   **{fmt: sum(ok) / len(ok) for fmt, ok in per_item[i].items()},
                   "outputs": per_out[i]}
                  for i in sorted(per_item)],
    }


def compare(a_path: str, b_path: str, n_boot: int = 2000) -> dict:
    """Paired difference b - a per group, with a 95% bootstrap interval that resamples entities."""
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    A = {it["id"]: it for it in a["items"]}
    rows = defaultdict(lambda: defaultdict(list))
    for it in b["items"]:
        base = A[it["id"]]
        for fmt in ("fewshot", "zeroshot"):
            rows[f"{it['split']}/{fmt}"][it["subject_qid"]].append(it[fmt] - base[fmt])
    rng = random.Random(0)
    out = {}
    for g, by_ent in sorted(rows.items()):
        ents = list(by_ent)
        n = sum(len(v) for v in by_ent.values())
        delta = sum(sum(v) for v in by_ent.values()) / n
        boots = []
        for _ in range(n_boot):
            pick = [by_ent[rng.choice(ents)] for _ in ents]
            boots.append(sum(sum(v) for v in pick) / sum(len(v) for v in pick))
        boots.sort()
        out[g] = {"delta": delta, "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]], "n": n}
    return out


def summarize(dirs: list[str]) -> None:
    """Mean and spread over the seed files (seed*.json) in each result folder, one column per folder."""
    runs = {d: [json.loads(f.read_text(encoding="utf-8")) for f in sorted(Path(d).glob("seed*.json"))] for d in dirs}
    groups = sorted({g for rs in runs.values() for r in rs for g in r["metrics"]})
    print(f"{'':20}" + "".join(f"{Path(d).name[-24:]:>28}" for d in dirs))
    for g in groups:
        cells = []
        for rs in runs.values():
            v = [r["metrics"][g]["accuracy"] for r in rs if g in r["metrics"]]
            m = sum(v) / len(v)
            sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
            cells.append(f"{m:.4f} +- {sd:.4f} (k={len(v)})")
        print(f"{g:20}" + "".join(f"{c:>28}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--data", default=str(DATA / "eval" / "eval.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--headline", default=HEADLINE, help="the group whose accuracy is the score")
    ap.add_argument("--out", help="write the full result (per-item outputs included) here")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "TRAINED"))
    ap.add_argument("--summary", nargs="+", metavar="DIR", help="folders of seed*.json results to tabulate")
    args = ap.parse_args()
    if args.summary:
        summarize(args.summary)
        return
    if args.compare:
        for g, r in compare(*args.compare).items():
            print(f"{g:20} delta {r['delta']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  n={r['n']}")
        return
    res = score(args.model, args.data, args.seed, args.bs, args.headline)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for g, m in res["metrics"].items():
        print(f"{g:20} {m['accuracy']:.4f}  95% CI [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]  n={m['n']}")
    print(json.dumps({"model": res["model"], "seed": res["seed"], "metric": args.headline, "score": res["score"]}))


if __name__ == "__main__":
    main()
