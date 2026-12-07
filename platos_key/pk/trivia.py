"""General trivia the model was not trained for: PopQA and Natural Questions, with three examples in the prompt and none.

  python -m pk.trivia OUT_DIR base=Qwen/Qwen3-1.7B-Base ours=EastonS/qwen3-1.7b-platos-key --catalogue facts.jsonl

The catalogue is the published dataset's: PopQA questions about its entities are left out. Each model's answers are saved
as OUT_DIR/<tag>.json and reused. An answer counts when it opens on an accepted answer, or when OUT_DIR/grades.json says
that it gives one later in its line.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from pk.bootstrap import paired
from pk.lm import LM
from pk.stopdiag import stop_rows

SIZES = {"popqa": 2000, "nq": 1000}
EXAMPLE_POOL = 200  # questions held back to draw the prompts' examples from
REVISIONS = {
    "akariasai/PopQA": "b049fcfd12a9c6a40d65c96df322d0ca606e1c2b",
    "google-research-datasets/nq_open": "5314128a9455765af1164e870dc1d7b233da8bcc",
}


def _read(repo: str, path: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision=REVISIONS[repo]))


def _question(text: str) -> str:
    return text[0].upper() + text[1:] + "?"


def _popqa(catalogue: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    facts = [json.loads(line) for line in catalogue.open(encoding="utf-8")]
    df = _read("akariasai/PopQA", "default/test/0000.parquet")
    seen = df.s_uri.str.rsplit("/", n=1).str[-1].isin({f["subject_qid"] for f in facts})
    seen |= df.subj.str.lower().isin({f["subject"].lower() for f in facts})
    df = df[~seen].sample(SIZES["popqa"] + EXAMPLE_POOL, random_state=0)
    rows = [
        {"id": f"popqa:{r.id}", "q": r.question, "answers": json.loads(r.possible_answers)} for r in df.itertuples()
    ]
    return rows[: SIZES["popqa"]], [(r["q"], r["answers"][0]) for r in rows[SIZES["popqa"] :]]


def _natural_questions() -> tuple[list[dict], list[tuple[str, str]]]:
    repo = "google-research-datasets/nq_open"
    test = _read(repo, "nq_open/validation/0000.parquet").sample(SIZES["nq"], random_state=0)
    train = _read(repo, "nq_open/train/0000.parquet").sample(EXAMPLE_POOL, random_state=0)
    rows = [
        {"id": f"nq:{k}", "q": _question(r.question), "answers": list(r.answer)}
        for k, r in enumerate(test.itertuples())
    ]
    return rows, [(_question(r.question), r.answer[0]) for r in train.itertuples()]


def build_items(catalogue: Path) -> list[dict]:
    items = []
    for name, (rows, pool) in (("popqa", _popqa(catalogue)), ("nq", _natural_questions())):
        rng = random.Random(0)
        for r in rows:
            head = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in rng.sample(pool, 3))
            tail = f"Question: {r['q']}\nAnswer:"
            items += [
                {**r, "set": f"{name}/fewshot", "prompt": head + tail},
                {**r, "set": f"{name}/zeroshot", "prompt": tail},
            ]
    return items


def summarize(answers: dict[str, list[dict]], grades: dict[str, bool]) -> dict:
    """Accuracy of each model on each set, and its difference from the first model with a 95% bootstrap interval."""
    first = next(iter(answers))
    out = {}
    for name in dict.fromkeys(r["set"] for r in answers[first]):
        right = {
            tag: {
                r["id"]: float(r["correct"] or grades.get(f"{tag}|{name}|{r['id']}", False))
                for r in rows
                if r["set"] == name
            }
            for tag, rows in answers.items()
        }
        ids = list(right[first])
        out[name] = {"n": len(ids), "accuracy": {t: float(np.mean(list(v.values()))) for t, v in right.items()}}
        out[name][f"minus {first}"] = {
            t: [float(x) for x in paired({i: v[i] - right[first][i] for i in ids}, ids, {i: i for i in ids})]
            for t, v in right.items()
            if t != first
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("models", nargs="+", help="tag=model, the one to compare with first")
    ap.add_argument("--catalogue", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    items = build_items(args.catalogue)
    answers = {}
    for spec in args.models:
        tag, model = spec.split("=", 1)
        saved = args.out / f"{tag}.json"
        if not saved.exists():
            lm, rows = LM(model), []
            for name in dict.fromkeys(i["set"] for i in items):
                asked = [i for i in items if i["set"] == name]
                rows += [
                    {"set": name, "id": r["id"], "output": r["output"], "correct": r["correct"]}
                    for r in stop_rows(lm, asked)
                ]
            saved.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            del lm
            torch.cuda.empty_cache()
        answers[tag] = json.loads(saved.read_text(encoding="utf-8"))
    graded = args.out / "grades.json"
    grades = json.loads(graded.read_text(encoding="utf-8"))["verdicts"] if graded.exists() else {}
    (args.out / "summary.json").write_text(json.dumps(summarize(answers, grades), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
