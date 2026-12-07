"""The stopping development panel and the untouched confirmation panel (competition/TRANSFER_THEORY.md section 27).

Development questions come from TriviaQA's train split, in pk.general's 3-shot format. They share no question id and
no normalized question text with the validation split or the few-shot pool. `start` sets read what a model does after
"Answer:", `after` what it does once the gold answer is written, and `stress` is the questions on which F stops at
once, so it estimates no rate. The confirmation panel is validation questions outside the retention gate's 2,000 rows.

  python -m pk.stopdev build DIR                    # dev.jsonl, confirm.jsonl, runs/eos-weight/panels.json
  python -m pk.stopdev run DIR PANEL TAG=MODEL ...  # DIR/PANEL-TAG.json, every full completion
  python -m pk.stopdev stress DIR F_CKPT            # DIR/stress.jsonl
  python -m pk.stopdev report DIR PANEL [--ref f]   # runs/eos-weight/PANEL.txt, PANEL.json
  python -m pk.stopdev retention DIR                # runs/eos-weight/triviaqa-retention.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from pk.final import BASE, arm_tag, general_file
from pk.general import subset, trivia_items, trivia_pool, trivia_split
from pk.knowledge import RUNS
from pk.lm import LM
from pk.stopdiag import stop_ids, stop_rows

SEED = 0  # pk.general's, which fixes the few-shot pool and the gate's 2,000 rows
START, SHORT, STRESS_POOL, CONFIRM = 1000, 500, 3000, 2000
NEW_TOKENS = 64
CAPS = (24, 64)
DRAWS = 4000
OUT = RUNS / "eos-weight"


def _norm(question: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in question.lower()).split())


def _unique(df):
    """The frame's first row per question id and per normalized question."""
    df = df.assign(key=df.question.map(_norm))
    return df.drop_duplicates("question_id").drop_duplicates("key")


def _write(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").split("\n") if line]


def build(out: Path) -> None:
    train, val = trivia_split("train"), trivia_split("validation")
    pool = trivia_pool(train, SEED)
    gate = subset(val, SEED)
    held = {*val.question.map(_norm), *pool.question.map(_norm)}
    ids = {*val.question_id, *pool.question_id}
    dev = _unique(train)
    dev = dev[~dev.key.isin(held) & ~dev.question_id.isin(ids)].sample(START + STRESS_POOL, random_state=SEED)
    items = trivia_items(dev, pool, SEED)
    golds = [r.answer["value"] for r in dev.itertuples()]
    rows = [{"set": "start/fewshot", **it} for it in items[:START]]
    rows += [{"set": "start/zeroshot", **it, "prompt": f"Question: {q}\nAnswer:"}
             for it, q in zip(items[:SHORT], dev.question[:SHORT], strict=True)]
    rows += [{"set": "after/fewshot", **it, "prompt": f"{it['prompt']} {g.strip()}"}
             for it, g in zip(items[:SHORT], golds[:SHORT], strict=True)]
    stress = [{"set": "stress", **it} for it in items[START:]]
    confirm = _unique(val)
    seen = {*gate.question.map(_norm)}
    confirm = confirm[~confirm.question_id.isin({*gate.question_id}) & ~confirm.key.isin(seen | {*pool.question.map(_norm)})]
    confirm = confirm.sample(CONFIRM, random_state=SEED)
    confirm = [{"set": "start/fewshot", **it} for it in trivia_items(confirm, pool, SEED)]
    out.mkdir(parents=True, exist_ok=True)
    panels = {name: {"rows": len(r), "sha256": _write(out / f"{name}.jsonl", r)}
              for name, r in (("dev", rows), ("stress-pool", stress), ("confirm", confirm))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "panels.json").write_text(json.dumps(panels, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(panels, indent=1))


def run(out: Path, panel: str, models: list[str], new_tokens: int) -> None:
    items = _read(out / f"{panel}.jsonl")
    sets = list(dict.fromkeys(it["set"] for it in items))
    for spec in models:
        tag, model = spec.split("=", 1)
        path = out / f"{panel}-{tag}.json"
        if path.exists():
            print(f"{path} exists, skipped", flush=True)
            continue
        start = time.time()
        lm = LM(model)
        rows = [{"set": s, **r} for s in sets for r in stop_rows(lm, [it for it in items if it["set"] == s], new_tokens)]
        rec = {"tag": tag, "model": model, "stop_ids": stop_ids(lm), "new_tokens": new_tokens,
               "seconds": round(time.time() - start), "rows": rows}
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(f"{path}: {rec['seconds']} s", flush=True)
        del lm
        torch.cuda.empty_cache()


def build_stress(out: Path, checkpoint: str) -> None:
    """The stress-pool questions F answers with nothing."""
    pool = _read(out / "stress-pool.jsonl")
    if not (out / "stress-pool-f.json").exists():
        run(out, "stress-pool", [f"f={checkpoint}"], CAPS[0])
    rec = json.loads((out / "stress-pool-f.json").read_text(encoding="utf-8"))
    rows = [it for it, r in zip(pool, rec["rows"], strict=True) if r["empty"]]
    path = OUT / "panels.json"
    panels = json.loads(path.read_text(encoding="utf-8"))
    panels["stress"] = {"rows": len(rows), "of": len(pool), "sha256": _write(out / "stress.jsonl", rows)}
    path.write_text(json.dumps(panels, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(panels["stress"]))


def completion(row: dict, tok, cap: int) -> dict:
    """One completion read at a budget of `cap` new tokens. `acceptable` is a nonempty first line, then EOS within the
    budget with nothing written after that line."""
    text = tok.decode(row["generated_tokens"][:cap], skip_special_tokens=True)
    first, _, rest = text.partition("\n")
    stopped = not row["hit_limit"] and row["length"] < cap
    blank = not first.strip()
    return {"blank": blank, "correct": row["correct"], "stopped": stopped,
            "follow_on": "Question:" in rest, "acceptable": not blank and stopped and not rest.strip(),
            "correct_acceptable": row["correct"] and stopped and not rest.strip(),
            "tokens": min(row["length"], cap)}


def _interval(d: np.ndarray, rng) -> list[float]:
    means = d[rng.integers(0, len(d), (DRAWS, len(d)))].mean(1)
    return [float(d.mean()), *(float(q) for q in np.quantile(means, (0.025, 0.975)))]


def _ci(x: list[float]) -> str:
    return f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"


def report(out: Path, panel: str, ref: str) -> None:
    recs = {p.stem.removeprefix(f"{panel}-"): json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(out.glob(f"{panel}-*.json"))}
    recs = {t: r for t, r in recs.items() if r["new_tokens"] == NEW_TOKENS}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    lines, summary = [], {}

    def say(s=""):
        lines.append(s)
        print(s)

    say(f"{panel}: {', '.join(recs)}; greedy, read at {' and '.join(map(str, CAPS))} new tokens")
    sets = list(dict.fromkeys(r["set"] for rec in recs.values() for r in rec["rows"]))
    keys = ("blank", "acceptable", "correct", "correct_acceptable", "follow_on", "stopped")
    for s in sets:
        rows = {t: [r for r in rec["rows"] if r["set"] == s] for t, rec in recs.items()}
        if s.startswith("after/"):
            say(f"-- {s}: right after the gold answer, n {len(next(iter(rows.values())))}")
            for t, rr in rows.items():
                v = {"p_eos": statistics.fmean(r["p_eos"] for r in rr),
                     "argmax_eos": statistics.fmean(r["first_is_stop"] for r in rr),
                     "ends_line": statistics.fmean(r["empty"] for r in rr)}
                summary[f"{s}/{t}"] = v
                say(f"   {t:14} mean P(EOS) {v['p_eos']:.3f}  EOS first {100 * v['argmax_eos']:5.1f}%  "
                    f"EOS or a newline first {100 * v['ends_line']:5.1f}%")
            continue
        for cap in CAPS:
            read = {t: [completion(r, tok, cap) for r in rr] for t, rr in rows.items()}
            say(f"-- {s}, {cap} tokens, n {len(next(iter(read.values())))}: percent of rows; differences from {ref}, "
                "paired by question")
            for t, rr in read.items():
                v = {k: statistics.fmean(r[k] for r in rr) for k in (*keys, "tokens")}
                diff = {}
                if ref in read and t != ref:
                    rng = np.random.default_rng(SEED)
                    for k in ("blank", "acceptable", "correct", "correct_acceptable"):
                        a, b = (np.array([r[k] for r in x], dtype=float) for x in (rr, read[ref]))
                        diff[k] = _interval(a - b, rng)
                summary[f"{s}/{cap}/{t}"] = {**v, "minus_ref": diff}
                say(f"   {t:14} " + "  ".join(f"{k} {100 * v[k]:5.1f}" for k in keys) + f"  mean tokens {v['tokens']:.1f}")
                if diff:
                    say("                  " + "; ".join(f"{k} {_ci(d)}" for k, d in diff.items()))
    if ref in recs:
        start = [r["logodds_eos_vs_best_other"] for r in recs[ref]["rows"] if r["set"] == "start/fewshot"]
        after = [r["logodds_eos_vs_best_other"] for r in recs[ref]["rows"] if r["set"] == "after/fewshot"]
        if start and after:
            say(f"-- {ref}'s EOS log-odds against its best other token, shifted by log(weight): a toy prediction only")
            for w in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01):
                cut = -math.log(w)
                v = {"blank": statistics.fmean(x > cut for x in start), "stops": statistics.fmean(x > cut for x in after)}
                summary[f"toy/{w}"] = v
                say(f"   weight {w:<5} EOS at the start {100 * v['blank']:5.1f}%  EOS after the answer {100 * v['stops']:5.1f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{panel}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"{panel}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def retention(out: Path) -> None:
    """TriviaQA 3-shot first-line accuracy against the base, paired by question, on the retention gate's ids (pk.general),
    on the confirmation panel and on both."""
    models = {p.stem.removeprefix("confirm-"): json.loads(p.read_text(encoding="utf-8"))
              for p in sorted(out.glob("confirm-*.json"))}

    def correct(rec: dict) -> dict[str, dict[str, int]]:
        name = Path(rec["model"]).name
        tag = arm_tag(name.removeprefix("key-")) if name.startswith("key-") else BASE
        gate = json.loads(general_file(tag).read_text(encoding="utf-8"))["items"]["triviaqa"]
        new = {r["id"]: r["correct"] for r in rec["rows"]}
        return {"gate": gate, "confirm": new, "both": gate | new}

    base = correct(models.pop("base"))
    summary = {}
    for t, rec in models.items():
        for name, got in correct(rec).items():
            ref = base[name]
            if got.keys() != ref.keys():
                raise ValueError(f"{t} and the base answered different {name} questions")
            d = np.array([int(v) - int(ref[i]) for i, v in got.items()], dtype=float)
            e = _interval(d, np.random.default_rng(SEED))
            summary[f"{t}/{name}"] = {"n": len(d), "correct": sum(got.values()), "base": sum(ref.values()), "difference": e}
            print(f"{t:8} {name:8} n {len(d)}  correct {sum(got.values())}  base {sum(ref.values())}  {_ci(e)}")
    (OUT / "triviaqa-retention.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("dir", type=Path)
    sub.add_parser("retention").add_argument("dir", type=Path)
    p = sub.add_parser("run")
    p.add_argument("dir", type=Path)
    p.add_argument("panel")
    p.add_argument("models", nargs="+", metavar="TAG=MODEL")
    p = sub.add_parser("stress")
    p.add_argument("dir", type=Path)
    p.add_argument("checkpoint")
    p = sub.add_parser("report")
    p.add_argument("dir", type=Path)
    p.add_argument("panel")
    p.add_argument("--ref", default="f")
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.dir)
    elif args.cmd == "run":
        run(args.dir, args.panel, args.models, NEW_TOKENS)
    elif args.cmd == "stress":
        build_stress(args.dir, args.checkpoint)
    elif args.cmd == "retention":
        retention(args.dir)
    else:
        report(args.dir, args.panel, args.ref)


if __name__ == "__main__":
    main()
