"""Find a model's "dark memories": facts it gets wrong when asked directly but provably knows.

Following the Plato's Key post (Hazy Research, 2026-11-25), a missed fact counts as a dark memory if
the model passes any of:
  fewshot    correct with 3 in-context examples of the same relation
  paraphrase correct under another wording of the question
  rank       the gold answer is the most likely of up to 50 same-relation candidates

Usage:
  python -m pk.probe --model Qwen/Qwen2.5-1.5B --out runs/qwen2.5-1.5b
  python -m pk.probe --model Qwen/Qwen2.5-1.5B --limit 300      # quick check

Writes <out>/facts.jsonl (one row per fact, with the tests it passed) and <out>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pk.facts import load_facts


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_correct(continuation: str, gold: str) -> bool:
    """Gold must appear right at the start of the continuation (an optional "the" / "a" is allowed)."""
    c, g = norm(continuation), norm(gold)
    if not g:
        return False
    for prefix in ("", "the ", "a ", "an "):
        if c.startswith(prefix + g):
            return True
    return False


class Model:
    def __init__(self, name: str, dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="cuda")
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = 10, bs: int = 64) -> list[str]:
        outs = []
        for i in range(0, len(prompts), bs):
            batch = self.tok(prompts[i : i + bs], return_tensors="pt", padding=True).to("cuda")
            gen = self.model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
            new = gen[:, batch["input_ids"].shape[1] :]
            texts = self.tok.batch_decode(new, skip_special_tokens=True)
            # keep only the first line: few-shot prompts go on to invent the next example
            outs.extend(t.split("\n")[0] for t in texts)
        return outs

    @torch.no_grad()
    def rank_first(self, prompt: str, candidates: list[str]) -> bool:
        """True if candidates[0] (gold) has the highest total log-prob as a continuation of prompt."""
        tok = self.tok
        p_ids = tok(prompt, add_special_tokens=True)["input_ids"]
        seqs, spans = [], []
        for c in candidates:
            c_ids = tok(" " + c, add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + c_ids)
            spans.append((len(p_ids), len(p_ids) + len(c_ids)))
        L = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device="cuda")
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        logits = self.model(input_ids=ids, attention_mask=att).logits.float()
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        scores = []
        for j, (a, b) in enumerate(spans):
            tgt = ids[j, a:b]
            scores.append(logp[j, a - 1 : b - 1].gather(-1, tgt[:, None]).sum().item())
        return max(range(len(scores)), key=scores.__getitem__) == 0


def fewshot_prompt(fact: dict, pool: list[dict], rng: random.Random, k: int = 3) -> str:
    shots = rng.sample([f for f in pool if f["subject"] != fact["subject"]], k)
    lines = [f["template"].format(f["subject"]) + " " + f["object"] + "." for f in shots]
    return "\n".join(lines + [fact["template"].format(fact["subject"])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="random subset of facts, for a quick check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out or f"runs/{args.model.split('/')[-1].lower()}")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    facts = load_facts(seed=args.seed)
    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f["relation"]].append(f)
    if args.limit:
        facts = rng.sample(facts, min(args.limit, len(facts)))

    t0 = time.time()
    m = Model(args.model)
    print(f"loaded {args.model} in {time.time() - t0:.0f}s; probing {len(facts)} facts")

    # Every test runs on every fact, so both definitions below can be computed.
    # 1. direct (zero-shot)
    direct = m.generate([f["template"].format(f["subject"]) for f in facts], bs=args.bs)
    for f, c in zip(facts, direct):
        f["direct_out"] = c
        f["direct"] = is_correct(c, f["object"])
    print(f"direct: {sum(f['direct'] for f in facts)}/{len(facts)} correct ({time.time() - t0:.0f}s)")

    # 2. few-shot with the main template
    fs_prompts = [fewshot_prompt(f, by_rel[f["relation"]], rng) for f in facts]
    for f, c in zip(facts, m.generate(fs_prompts, bs=args.bs)):
        f["fewshot_out"] = c
        f["fewshot"] = is_correct(c, f["object"])
    print(f"fewshot: {sum(f['fewshot'] for f in facts)}/{len(facts)} correct ({time.time() - t0:.0f}s)")

    # 3. paraphrases, zero-shot and few-shot (the few-shot one uses the paraphrase for every example)
    def para(f, t):
        g = dict(f, template=t)
        pool = [dict(p, template=t) for p in by_rel[f["relation"]]]
        return g, pool

    para_jobs = [(f, t) for f in facts for t in f["paraphrases"]]
    zs_outs = m.generate([t.format(f["subject"]) for f, t in para_jobs], bs=args.bs)
    fs_outs = m.generate([fewshot_prompt(*para(f, t), rng) for f, t in para_jobs], bs=args.bs)
    for f in facts:
        f["paraphrase"] = f["paraphrase_fs"] = False
    for (f, _), zc, fc in zip(para_jobs, zs_outs, fs_outs):
        f["paraphrase"] = f["paraphrase"] or is_correct(zc, f["object"])
        f["paraphrase_fs"] = f["paraphrase_fs"] or is_correct(fc, f["object"])

    # 4. candidate ranking (skipped for relations with few classes, where it is close to chance)
    for f in facts:
        f["rank"] = (
            None if f["n_classes"] < 10 else m.rank_first(f["template"].format(f["subject"]), f["candidates"])
        )
    print(f"dark-memory tests done ({time.time() - t0:.0f}s)")

    for f in facts:
        # loose = the Plato's Key post's definition: missed zero-shot, passed any other test
        if f["direct"]:
            f["status"] = "known"
        elif f["fewshot"] or f["paraphrase"] or f["rank"]:
            f["status"] = "dark"
        else:
            f["status"] = "unknown"
        # strict = format held fixed by few-shot: still wrong with 3 examples, yet a paraphrase
        # (also few-shot) or the candidate ranking shows the model has it
        if f["fewshot"]:
            f["strict"] = "known"
        elif f["paraphrase_fs"] or f["rank"]:
            f["strict"] = "dark"
        else:
            f["strict"] = "unknown"

    with (out / "facts.jsonl").open("w", encoding="utf-8") as fh:
        for f in facts:
            row = {k: v for k, v in f.items() if k != "candidates"}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {"model": args.model, "n": len(facts)}
    for key in ("status", "strict"):
        summary[key] = dict(Counter(f[key] for f in facts))
    dark = [f for f in facts if f["strict"] == "dark"]
    summary["strict_dark_by_test"] = {t: sum(1 for f in dark if f.get(t)) for t in ("paraphrase_fs", "rank")}
    summary["by_relation"] = {}
    for rel in sorted({f["relation"] for f in facts}):
        fs = [f for f in facts if f["relation"] == rel]
        summary["by_relation"][rel] = dict(Counter(f["strict"] for f in fs), n=len(fs))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for key, label in (("status", "loose (post's definition)"), ("strict", "strict (format fixed)")):
        o = Counter(f[key] for f in facts)
        miss = o["dark"] + o["unknown"]
        share = f"{o['dark'] / miss:.0%}" if miss else "n/a"
        print(f"{label:28} known={o['known']} dark={o['dark']} unknown={o['unknown']}  dark share of misses={share}")
    print("strict dark, by test:", summary["strict_dark_by_test"])
    print(f"wrote {out}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
