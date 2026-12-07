"""TriviaQA stopping diagnostics, saved per row (competition/TRANSFER_THEORY.md section 22.5): pk.general's prompts,
seed 0, batch 32 and greedy 24-token decoding, with each row's first-step stop probability and rank, the first token
chosen, the best non-stop token, the output's length and whether it hit the limit. Decoding is pk.lm.LM.generate's,
with the first step's logits kept, so the empty answers are the gate's own.

  python -m pk.stopdiag OUT_DIR base=Qwen/Qwen3-1.7B-Base f=CHECKPOINT
  python -m pk.stopdiag OUT_DIR --summarize     # summary.json over every stop-<tag>.json in OUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from pk.catalogue import is_correct
from pk.general import trivia_prompts
from pk.lm import LM

BATCH = 32
NEW_TOKENS = 24


def stop_ids(lm: LM) -> list[int]:
    ids = lm.model.generation_config.eos_token_id
    ids = [ids] if isinstance(ids, int) else list(ids or [])
    return sorted({*ids, lm.tok.eos_token_id})


@torch.no_grad()
def stop_rows(lm: LM, items: list[dict], new_tokens: int = NEW_TOKENS) -> list[dict]:
    """One record per item {id, prompt, answers}, in order."""
    stops = stop_ids(lm)
    eos = lm.tok.eos_token_id
    out = []
    for i in range(0, len(items), BATCH):
        batch = items[i : i + BATCH]
        enc = lm.tok([it["prompt"] for it in batch], return_tensors="pt", padding=True).to("cuda")
        gen = lm.model.generate(**enc, max_new_tokens=new_tokens, do_sample=False, pad_token_id=lm.tok.pad_token_id,
                                return_dict_in_generate=True, output_logits=True)
        new = gen.sequences[:, enc["input_ids"].shape[1] :]
        first = gen.logits[0].float()
        logp = first.log_softmax(-1)
        stop_logp = logp[:, stops].logsumexp(-1)
        eos_rank = (first > first[:, eos : eos + 1]).sum(-1) + 1
        rest = first.clone()
        rest[:, stops] = float("-inf")
        best = rest.argmax(-1)
        texts = lm.tok.batch_decode(new, skip_special_tokens=True)
        for j, it in enumerate(batch):
            ids = new[j].tolist()
            stop_at = next((k for k, t in enumerate(ids) if t in stops), None)
            answer = texts[j].split("\n")[0]
            out.append({
                "row": i + j, "id": it["id"],
                "prompt_sha256": hashlib.sha256(it["prompt"].encode("utf-8")).hexdigest(),
                "first_token": ids[0], "first_is_stop": ids[0] in stops, "first_argmax": int(first[j].argmax()),
                "p_eos": float(logp[j, eos].exp()), "p_stop": float(stop_logp[j].exp()), "eos_rank": int(eos_rank[j]),
                "best_other": int(best[j]), "p_best_other": float(logp[j, best[j]].exp()),
                "logodds_eos_vs_best_other": float(logp[j, eos] - logp[j, best[j]]),
                "generated_tokens": ids[: stop_at] if stop_at is not None else ids,
                "length": stop_at if stop_at is not None else len(ids), "hit_limit": stop_at is None,
                "output": answer, "empty": not answer.strip(), "correct": is_correct(answer, it["answers"]),
            })
    return out


def summarize(rows: list[dict]) -> dict:
    """Row-based rates over every generated row, and the historical accuracy: pk.general keys its TriviaQA items by
    question id, so a repeated id keeps its last row."""
    n = len(rows)
    last = {r["id"]: r["correct"] for r in rows}
    return {
        "rows": n, "unique_ids": len(last),
        "empty": sum(r["empty"] for r in rows) / n,
        "first_is_stop": sum(r["first_is_stop"] for r in rows) / n,
        "empty_and_first_stop": sum(r["empty"] and r["first_is_stop"] for r in rows),
        "empty_rows": sum(r["empty"] for r in rows),
        "accuracy_historical": sum(last.values()) / len(last),
        "accuracy_rows": sum(r["correct"] for r in rows) / n,
        "p_eos_median": statistics.median(r["p_eos"] for r in rows),
        "p_eos_mean": statistics.fmean(r["p_eos"] for r in rows),
        "eos_rank_1": sum(r["eos_rank"] == 1 for r in rows) / n,
        "eos_rank_le_5": sum(r["eos_rank"] <= 5 for r in rows) / n,
        "length_mean": statistics.fmean(r["length"] for r in rows),
        "hit_limit": sum(r["hit_limit"] for r in rows) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="writes stop-<tag>.json here, one record per row")
    ap.add_argument("models", nargs="*", metavar="TAG=MODEL")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tq = trivia_prompts(0)
    for spec in args.models:
        tag, model = spec.split("=", 1)
        path = args.out / f"stop-{tag}.json"
        if path.exists():
            print(f"{tag}: {path} exists, skipped", flush=True)
            continue
        start = time.time()
        lm = LM(model)
        rows = stop_rows(lm, tq)
        rec = {"tag": tag, "model": model, "stop_ids": stop_ids(lm), "batch": BATCH, "new_tokens": NEW_TOKENS,
               "seconds": round(time.time() - start), "summary": summarize(rows), "rows": rows}
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(f"{tag}: {json.dumps(rec['summary'])}", flush=True)
        del lm
        torch.cuda.empty_cache()
    if args.summarize:
        recs = {p.stem[5:]: json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.out.glob("stop-*.json"))}
        summary = {tag: {"model": r["model"], **r["summary"]} for tag, r in recs.items()}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        for tag, s in summary.items():
            print(f"{tag}: empty {100 * s['empty']:.2f}%  first stop {100 * s['first_is_stop']:.2f}%  "
                  f"p_eos median {s['p_eos_median']:.4f}  acc hist {100 * s['accuracy_historical']:.1f}% "
                  f"rows {100 * s['accuracy_rows']:.1f}%  len {s['length_mean']:.1f}  limit {100 * s['hit_limit']:.1f}%")


if __name__ == "__main__":
    main()
