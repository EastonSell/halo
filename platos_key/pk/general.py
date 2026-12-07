"""General-ability regression panel: does fact training cost the model anything outside the fact catalogue?

Six public tasks, scored as lm-evaluation-harness scores them, on fixed seeded subsets so two models see the same
items: ARC-Easy and ARC-Challenge (test, length-normalized log-likelihood), HellaSwag (validation), WinoGrande
(validation, partial scoring), MMLU (test, 5-shot letter choice) and TriviaQA (validation, 3-shot, greedy, an
alias opening the answer). Files come from the Hub as parquet; no token is needed.

  python -m pk.general --model Qwen/Qwen3-1.7B-Base --out runs/general/base.json
  python -m pk.general --compare runs/general/base.json runs/general/trained.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from pk.catalogue import is_correct
from pk.lm import LM

SUBSET = 2000  # items per task, for the tasks larger than this
MMLU_SHOTS = 5
TRIVIA_SHOTS = 3
LETTERS = "ABCD"


def parquet(repo: str, path: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))


def subset(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    return df if len(df) <= SUBSET else df.sample(SUBSET, random_state=seed).sort_index()


def hellaswag_text(s: str) -> str:
    s = s.strip().replace(" [title]", ". ")
    s = re.sub(r"\[.*?\]", "", s)
    return s.replace("  ", " ")


def choice_tasks(seed: int) -> dict[str, list[dict]]:
    """Per task: items {id, context(s), continuations, gold, norm}; `norm` scores log-likelihood per character."""
    tasks = {}
    for name, cfg in (("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")):
        df = subset(parquet("allenai/ai2_arc", f"{cfg}/test-00000-of-00001.parquet"), seed)
        tasks[name] = [
            {"id": r.id, "contexts": [f"Question: {r.question}\nAnswer:"] * len(r.choices["text"]),
             "continuations": [" " + t for t in r.choices["text"]],
             "gold": list(r.choices["label"]).index(r.answerKey), "norm": True}
            for r in df.itertuples()
        ]
    df = subset(parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"), seed)
    tasks["hellaswag"] = [
        {"id": str(r.ind), "contexts": [hellaswag_text(f"{r.activity_label}: {r.ctx_a} {r.ctx_b.capitalize()}")] * 4,
         "continuations": [" " + hellaswag_text(e) for e in r.endings], "gold": int(r.label), "norm": True}
        for r in df.itertuples()
    ]
    df = subset(parquet("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"), seed)
    items = []
    for k, r in enumerate(df.itertuples()):
        cut = r.sentence.index("_")
        rest = " " + r.sentence[cut + 1 :].strip()
        items.append({"id": str(k), "contexts": [r.sentence[:cut] + o for o in (r.option1, r.option2)],
                      "continuations": [rest, rest], "gold": int(r.answer) - 1, "norm": False})
    tasks["winogrande"] = items
    return tasks


def mmlu_prompts(seed: int) -> list[dict]:
    dev = parquet("cais/mmlu", "all/dev-00000-of-00001.parquet")
    test = subset(parquet("cais/mmlu", "all/test-00000-of-00001.parquet"), seed)

    def block(r, answer: bool) -> str:
        opts = "".join(f"\n{L}. {c}" for L, c in zip(LETTERS, r.choices))
        return f"{r.question.strip()}{opts}\nAnswer:" + (f" {LETTERS[r.answer]}\n\n" if answer else "")

    shots = {s: [block(r, True) for r in g.head(MMLU_SHOTS).itertuples()] for s, g in dev.groupby("subject")}
    return [
        {"id": str(k), "gold": int(r.answer),
         "prompt": f"The following are multiple choice questions (with answers) about "
                   f"{r.subject.replace('_', ' ')}.\n\n" + "".join(shots[r.subject]) + block(r, False)}
        for k, r in test.iterrows()
    ]


def trivia_split(split: str) -> pd.DataFrame:
    return parquet("mandarjoshi/trivia_qa", f"rc.nocontext/{split}-00000-of-00001.parquet")


def trivia_pool(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The train questions the 3-shot examples are drawn from."""
    return train.sample(200, random_state=seed)


def trivia_items(questions: pd.DataFrame, pool: pd.DataFrame, seed: int) -> list[dict]:
    """One 3-shot item per question, in order, its examples drawn from `pool`."""
    rng = random.Random(seed)
    shots = [(r.question, r.answer["value"]) for r in pool.itertuples()]
    out = []
    for r in questions.itertuples():
        head = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in rng.sample(shots, TRIVIA_SHOTS))
        golds = list(dict.fromkeys([r.answer["value"], *r.answer["aliases"]]))
        out.append({"id": r.question_id, "prompt": head + f"Question: {r.question}\nAnswer:", "answers": golds})
    return out


def trivia_prompts(seed: int) -> list[dict]:
    pool = trivia_pool(trivia_split("train"), seed)
    return trivia_items(subset(trivia_split("validation"), seed), pool, seed)


@torch.no_grad()
def loglik(lm: LM, pairs: list[tuple[str, str]], bs: int) -> list[tuple[float, int]]:
    """(sum log-prob, token count) of each continuation given its context."""
    tok = lm.tok
    enc = []
    for ctx, cont in pairs:
        c = tok(ctx)["input_ids"]
        whole = tok(ctx + cont)["input_ids"]
        enc.append((whole, len(c)))
    order = sorted(range(len(enc)), key=lambda k: -len(enc[k][0]))
    res = [None] * len(enc)
    for i in range(0, len(order), bs):
        idx = order[i : i + bs]
        width = len(enc[idx[0]][0])
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, k in enumerate(idx):
            seq = enc[k][0]
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        logp = lm.model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float().log_softmax(-1)
        for row, k in enumerate(idx):
            seq, n_ctx = enc[k]
            target = torch.tensor(seq[n_ctx:], device="cuda")
            lp = logp[row, n_ctx - 1 : len(seq) - 1].gather(-1, target[:, None]).sum().item()
            res[k] = (lp, len(seq) - n_ctx)
    return res


def score_choices(lm: LM, items: list[dict], bs: int) -> list[bool]:
    pairs = [(c, x) for it in items for c, x in zip(it["contexts"], it["continuations"])]
    ll = iter(loglik(lm, pairs, bs))
    ok = []
    for it in items:
        scores = []
        for x in it["continuations"]:
            lp, _ = next(ll)
            scores.append(lp / len(x) if it["norm"] else lp)
        ok.append(max(range(len(scores)), key=scores.__getitem__) == it["gold"])
    return ok


@torch.no_grad()
def score_mmlu(lm: LM, items: list[dict], bs: int) -> list[bool]:
    letters = [lm.tok(" " + L)["input_ids"][-1] for L in LETTERS]
    order = sorted(range(len(items)), key=lambda k: -len(items[k]["prompt"]))
    pred = [None] * len(items)
    for i in range(0, len(order), bs):
        idx = order[i : i + bs]
        enc = lm.tok([items[k]["prompt"] for k in idx], return_tensors="pt", padding=True).to("cuda")
        last = lm.model(**enc, logits_to_keep=1).logits[:, -1, letters]
        for row, k in enumerate(idx):
            pred[k] = int(last[row].argmax())
    return [p == it["gold"] for p, it in zip(pred, items)]


def score(model: str, seed: int, bs: int) -> dict:
    t0 = time.time()
    lm = LM(model)
    per_task = {}
    for name, items in choice_tasks(seed).items():
        per_task[name] = dict(zip((it["id"] for it in items), score_choices(lm, items, bs)))
    mm = mmlu_prompts(seed)
    per_task["mmlu"] = dict(zip((it["id"] for it in mm), score_mmlu(lm, mm, max(1, bs // 4))))
    tq = trivia_prompts(seed)
    outs = lm.generate([it["prompt"] for it in tq], bs=bs, max_new_tokens=24)
    per_task["triviaqa"] = {it["id"]: is_correct(o, it["answers"]) for it, o in zip(tq, outs)}
    empty = sum(not o.split("\n")[0].strip() for o in outs) / len(outs)
    metrics = {}
    for name, ok in per_task.items():
        p, n = sum(ok.values()) / len(ok), len(ok)
        metrics[name] = {"accuracy": p, "n": n, "stderr": math.sqrt(p * (1 - p) / n)}
    metrics["mean"] = {"accuracy": sum(m["accuracy"] for m in metrics.values()) / len(metrics)}
    return {"model": model, "seed": seed, "metrics": metrics, "empty_answers": {"triviaqa": empty},
            "seconds": round(time.time() - t0),
            "items": {k: {i: bool(v) for i, v in ok.items()} for k, ok in per_task.items()}}


def compare(a: dict, b: dict) -> dict:
    """Paired difference b - a per task, with a 95% interval from the per-item differences."""
    out = {}
    for task, ia in a["items"].items():
        d = [int(b["items"][task][i]) - int(v) for i, v in ia.items()]
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
        h = 1.96 * sd / math.sqrt(len(d))
        out[task] = {"a": a["metrics"][task]["accuracy"], "b": b["metrics"][task]["accuracy"], "delta": m,
                     "ci95": [m - h, m + h]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)
        for task, r in compare(a, b).items():
            print(f"{task:14} {r['a']:7.1%} -> {r['b']:7.1%}  {r['delta']:+7.1%}  "
                  f"[{r['ci95'][0]:+.1%}, {r['ci95'][1]:+.1%}]")
        return
    res = score(args.model, args.seed, args.bs)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps({"model": res["model"], "seconds": res["seconds"],
                      **{k: round(v["accuracy"], 4) for k, v in res["metrics"].items()}}))


if __name__ == "__main__":
    main()
