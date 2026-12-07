"""Teacher-student gap on small capability tasks, each a few-shot text completion with a one-span answer.

Nine synthetic skills with a difficulty level and three public sets. Every task holds a test split, a dev split
its level is set on, and a disjoint training pool its shots come from. An answer is the first generated line
(8 greedy tokens, normalized exact match) or the label with the highest next-token logit.

  python -m pk.gap --model Qwen/Qwen3-1.7B-Base --tasks all --n 300 --out runs/phase0/gap-1.7b.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from pk.bootstrap import ci, paired
from pk.catalogue import norm
from pk.general import parquet
from pk.knowledge import RUNS
from pk.lm import LM

MAX_NEW_TOKENS = 8
POOL = 5000  # examples in a synthetic pool, and the least any pool may hold
PUBLIC_POOL = 20000  # the most a public pool keeps
RESERVE = 1000  # held-out items per task: the last DEV are its dev split, the rest its test split
DEV = 150
DRAWS = 100  # tries per example before a skill's input space counts as too small for its level
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
MODULI = (3, 4, 6, 7, 8, 9, 11, 12, 13)  # 2, 5 and 10 are read off the last digit
WORDS = ("banana", "letter", "coffee", "window", "summer", "planet", "bottle", "mirror", "pepper", "yellow",
         "school", "garden", "rabbit", "silver", "puzzle", "cotton", "hammer", "ribbon", "tunnel", "butter",
         "cherry", "forest", "island", "market")
PY_NAMES = {"len": len, "max": max, "min": min, "sum": sum}
NLI_LABELS = ("True", "Neither", "False")  # SNLI's 0 entailment, 1 neutral, 2 contradiction


@dataclass(frozen=True)
class Task:
    """Examples are {id, x, y, key, group}: the input text, its answer, the identity the pool must not share,
    and the cluster a bootstrap resamples it with."""

    name: str
    test: list[dict]
    dev: list[dict]
    pool: list[dict]
    shots: int
    source: str = "synthetic"
    level: int | None = None
    labels: tuple[str, ...] = ()  # when set, the answer is the label with the highest next-token logit
    join: str = " "  # between an input and its answer
    sep: str = "\n"  # between shots
    notes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Skill:
    draw: Callable[[random.Random, int], tuple[str, str, str]]  # (input, answer, key) at a difficulty level
    level: int
    shots: int = 5
    join: str = " "


def example(task: str, x: str, y: str, key: str, group: str | None = None) -> dict:
    """An example with an id that depends only on its task and input; it is its own cluster unless `group` is set."""
    uid = hashlib.sha256(f"{task}|{x}".encode()).hexdigest()[:12]
    return {"id": uid, "x": x, "y": y, "key": key, "group": group or uid}


def draw_addsub(rng: random.Random, level: int) -> tuple[str, str, str]:
    """`level` 4-digit numbers joined by + and -; the key is the numbers, whatever their order and signs."""
    numbers = [rng.randrange(1000, 10000) for _ in range(level)]
    total, expr = numbers[0], str(numbers[0])
    for n in numbers[1:]:
        sign = rng.choice((1, -1))
        total += sign * n
        expr += f" {'+' if sign > 0 else '-'} {n}"
    return f"{expr} =", str(total), " ".join(map(str, sorted(numbers)))


def draw_mult(rng: random.Random, level: int) -> tuple[str, str, str]:
    """A `level`-digit number times a 2-digit number; a product and its commuted form share a key."""
    a, b = rng.randrange(10 ** (level - 1), 10**level), rng.randrange(10, 100)
    return f"{a} * {b} =", str(a * b), f"{min(a, b)}*{max(a, b)}"


def draw_modular(rng: random.Random, level: int) -> tuple[str, str, str]:
    """A `level`-digit number modulo one of MODULI."""
    a, m = rng.randrange(10 ** (level - 1), 10**level), rng.choice(MODULI)
    x = f"{a} mod {m} ="
    return x, str(a % m), x


def draw_date_offset(rng: random.Random, level: int) -> tuple[str, str, str]:
    """2 to `level` days after or before a date, inside 2023; both directions between two dates share a key."""
    n = rng.randrange(2, level + 1)
    first = rng.randrange(365 - n)
    early, late = (date(2023, 1, 1) + timedelta(days=d) for d in (first, first + n))
    after = rng.random() < 0.5
    start, end = (f"{MONTHS[d.month - 1]} {d.day}" for d in ((early, late) if after else (late, early)))
    return f"In 2023, the date {n} days {'after' if after else 'before'} {start} is", end, f"{first}:{n}"


def draw_sort_digits(rng: random.Random, level: int) -> tuple[str, str, str]:
    """Sort a string of `level` nonzero digits."""
    digits = "".join(rng.choice("123456789") for _ in range(level))
    x = f"The digits of {digits} in ascending order:"
    return x, "".join(sorted(digits)), x


def draw_reverse(rng: random.Random, level: int) -> tuple[str, str, str]:
    """Reverse a string of `level` random lowercase letters."""
    word = "".join(rng.choice(string.ascii_lowercase) for _ in range(level))
    x = f"{word} spelled backwards is"
    return x, word[::-1], x


def bool_expr(rng: random.Random, ops: int) -> tuple[str, bool]:
    """A parenthesized and/or/not expression with `ops` binary operators, and its value."""
    if ops == 0:
        text, value = rng.choice((("True", True), ("False", False)))
    else:
        left = rng.randrange(ops)
        (a, va), (b, vb) = bool_expr(rng, left), bool_expr(rng, ops - 1 - left)
        text, value = (f"({a} and {b})", va and vb) if rng.random() < 0.5 else (f"({a} or {b})", va or vb)
    return (f"not {text}", not value) if rng.random() < 0.3 else (text, value)


def draw_boolean(rng: random.Random, level: int) -> tuple[str, str, str]:
    """A boolean expression with `level` binary operators; half the answers are True."""
    want = rng.random() < 0.5
    text, value = bool_expr(rng, level)
    while value != want:
        text, value = bool_expr(rng, level)
    x = f"{text[1:-1] if text[0] == '(' else text} evaluates to"
    return x, str(value), x


def draw_base_convert(rng: random.Random, level: int) -> tuple[str, str, str]:
    """A `level`-bit number (top four bits not all zero) from binary, octal or hexadecimal to decimal; the key is
    the number, so a test number is in the pool in no base."""
    value = rng.randrange(2 ** (level - 4), 2**level)
    return f"{rng.choice((bin, oct, hex))(value)} in decimal is", str(value), str(value)


def int_operand(rng: random.Random) -> str:
    """A small integer literal, or a call on a word or a short list that returns one."""
    numbers = [rng.randrange(1, 20) for _ in range(rng.randrange(3, 5))]
    word = rng.choice(WORDS)
    calls = (f"len('{word}')", f"'{word}'.count('{rng.choice(word)}')", f"max({numbers})", f"min({numbers})",
             f"sum({numbers})")
    return rng.choice((str(rng.randrange(2, 20)), str(rng.randrange(2, 20)), *calls))


def draw_pyexpr(rng: random.Random, level: int) -> tuple[str, str, str]:
    """What the Python prompt prints for an integer expression with `level` binary operators."""
    while True:
        expr = int_operand(rng)
        for _ in range(level):
            op = rng.choices(("+", "-", "*", "//", "%"), weights=(3, 3, 3, 1, 1))[0]
            expr += f" {op} " + (str(rng.randrange(2, 10)) if op in ("//", "%") else int_operand(rng))
        value = eval(expr, {"__builtins__": {}}, PY_NAMES)
        if abs(value) < 10**6:
            return f">>> {expr}", repr(value), f">>> {expr}"


# A default level is the easiest tried at which Qwen3-1.7B-Base answers about half of its dev items or fewer, which
# leaves a teacher the most room. sort_digits and boolean have no such level and take the hardest that keeps answers
# readable and prompts under 200 tokens; modular and base_convert take the easiest whose inputs fill a pool.
SKILLS = {
    "addsub": Skill(draw_addsub, level=3),
    "mult": Skill(draw_mult, level=3),
    "modular": Skill(draw_modular, level=3),
    "date_offset": Skill(draw_date_offset, level=40),
    "sort_digits": Skill(draw_sort_digits, level=6),
    "reverse": Skill(draw_reverse, level=4),
    "boolean": Skill(draw_boolean, level=6),
    "base_convert": Skill(draw_base_convert, level=12),
    "pyexpr": Skill(draw_pyexpr, level=1, join="\n"),
}


def build_skill(name: str, level: int | None, seed: int) -> Task:
    """Held-out items with distinct keys, then a pool of distinct inputs from another seed with none of their
    keys."""
    skill = SKILLS[name]
    level = skill.level if level is None else level

    def split(part: str, n: int, banned: set[str], by_key: bool) -> list[dict]:
        rng, out, seen = random.Random(f"{name}:{level}:{part}:{seed}"), [], set()
        for _ in range(DRAWS * n):
            x, y, key = skill.draw(rng, level)
            mark = key if by_key else x
            if key not in banned and mark not in seen:
                seen.add(mark)
                out.append(example(name, x, y, key))
                if len(out) == n:
                    return out
        raise ValueError(f"{name} at level {level} has too few distinct inputs for {n} {part} examples")

    held = split("test", RESERVE, set(), True)
    pool = split("pool", POOL, {e["key"] for e in held}, False)
    return Task(name, held[:-DEV], held[-DEV:], pool, skill.shots, level=level, join=skill.join)


def public_task(name: str, source: str, held: list[dict], pool: list[dict], seed: int, **layout) -> Task:
    """Held-out items and pool in seeded order; a pool example that shares a key with a held-out one is dropped."""
    held = list({e["key"]: e for e in held}.values())
    keys = {e["key"] for e in held}
    kept = list({e["key"]: e for e in pool if e["key"] not in keys}.values())
    for part, rows in (("test", held), ("pool", kept)):
        random.Random(f"{name}:{part}:{seed}").shuffle(rows)
    notes = {"held_available": len(held), "pool_available": len(kept),
             "pool_overlap_dropped": sum(e["key"] in keys for e in pool)}
    held = held[:RESERVE]
    return Task(name, held[:-DEV], held[-DEV:], kept[:PUBLIC_POOL], source=source, notes=notes, **layout)


def build_letter_task(name: str, repo: str, letters: str, shots: int, cluster: str, seed: int) -> Task:
    """A lettered multiple-choice set keyed by its question and clustered by its `cluster` column. The official
    test labels are withheld, so the validation split is held out and the train split is the pool."""

    def rows(split: str) -> list[dict]:
        out = []
        for r in parquet(repo, f"data/{split}-00000-of-00001.parquet").itertuples():
            options = "".join(f"\n{L}. {text}" for L, text in zip(letters, r.choices["text"], strict=True))
            out.append(example(name, f"Question: {r.question.strip()}{options}\nAnswer:", r.answerKey,
                               norm(r.question), norm(getattr(r, cluster))))
        return out

    return public_task(name, repo, rows("validation"), rows("train"), seed, shots=shots, labels=tuple(letters),
                       sep="\n\n")


def build_snli(seed: int) -> Task:
    """SNLI test against a sample of train, keyed by the sentence pair and clustered by premise; train rows on a
    test premise are left out."""

    def rows(df) -> list[dict]:
        return [
            example("snli", f"Premise: {r.premise.strip()}\nHypothesis: {r.hypothesis.strip()}\n"
                    "True, False, or Neither?", NLI_LABELS[r.label], norm(f"{r.premise} | {r.hypothesis}"),
                    norm(r.premise))
            for r in df[df.label >= 0].itertuples()
        ]

    test = parquet("stanfordnlp/snli", "plain_text/test-00000-of-00001.parquet")
    train = parquet("stanfordnlp/snli", "plain_text/train-00000-of-00001.parquet")
    train = train.sample(2 * PUBLIC_POOL, random_state=seed)
    train = train[~train.premise.map(norm).isin(set(test.premise.map(norm)))]
    return public_task("snli", "stanfordnlp/snli", rows(test), rows(train), seed, shots=3, labels=NLI_LABELS,
                       sep="\n\n")


PUBLIC = {
    # CommonsenseQA (Talmor et al., 2019): MIT license.
    "commonsense_qa": partial(build_letter_task, "commonsense_qa", "tau/commonsense_qa", "ABCDE", 3,
                              "question_concept"),
    # QASC (Khot et al., 2020): CC BY 4.0. Its questions are written from a few hundred source facts.
    "qasc": partial(build_letter_task, "qasc", "allenai/qasc", "ABCDEFGH", 2, "fact1"),
    # SNLI (Bowman et al., 2015): CC BY-SA 4.0.
    "snli": build_snli,
}


def verify_task(task: Task) -> None:
    """Raises when the pool repeats a held-out item's input or key, two held-out items share one, the pool holds
    fewer than POOL examples, or an answer of a label task is not one of its labels."""
    held = task.test + task.dev
    keys, inputs = {e["key"] for e in held}, {e["x"] for e in held}
    shared = [e["x"] for e in task.pool if e["key"] in keys or e["x"] in inputs]
    if shared:
        raise RuntimeError(f"{task.name}: {len(shared)} pool examples repeat a held-out item, e.g. {shared[0]!r}")
    if min(len(keys), len(inputs)) < len(held):
        raise RuntimeError(f"{task.name}: {len(held) - min(len(keys), len(inputs))} held-out items repeat another")
    if len(task.pool) < POOL:
        raise RuntimeError(f"{task.name}: the pool holds {len(task.pool)} examples, fewer than {POOL}")
    unlabelled = [e["y"] for e in held + task.pool if task.labels and e["y"] not in task.labels]
    if unlabelled:
        raise RuntimeError(f"{task.name}: {len(unlabelled)} answers are none of {task.labels}, e.g. "
                           f"{unlabelled[0]!r}")


def build_task(spec: str, seed: int) -> Task:
    """`spec` is a task name, or `name:level` to move a synthetic skill off its default difficulty."""
    name, _, level = spec.partition(":")
    if name in SKILLS:
        task = build_skill(name, int(level) if level else None, seed)
    elif name in PUBLIC and not level:
        task = PUBLIC[name](seed)
    else:
        raise ValueError(f"unknown task {spec!r}: the tasks are {', '.join((*SKILLS, *PUBLIC))}, and only a "
                         "synthetic skill takes a level")
    verify_task(task)
    return task


def fewshot_prompts(task: Task, items: list[dict], seed: int) -> list[str]:
    """Each item behind its own shots, sampled from the pool by a generator seeded with the item's id."""
    out = []
    for it in items:
        shots = random.Random(f"{seed}:{it['id']}").sample(task.pool, task.shots)
        head = "".join(s["x"] + task.join + s["y"] + task.sep for s in shots)
        out.append(head + it["x"] + task.join.rstrip(" "))
    return out


def describe(tok, task: Task, items: list[dict], prompts: list[str]) -> dict:
    """Sizes, token lengths and the majority-answer baseline of a run, before any model output. Raises when an
    answer cannot be read: a label of several tokens, or a gold answer that fills MAX_NEW_TOKENS, whose match
    would not show that the line ended there."""
    lengths = [len(ids) for ids in tok(prompts)["input_ids"]]
    answers = [task.join.replace("\n", "") + a for a in (task.labels or [it["y"] for it in items])]
    longest = max(len(ids) for ids in tok(answers)["input_ids"])
    budget = 1 if task.labels else MAX_NEW_TOKENS - 1
    if longest > budget:
        raise RuntimeError(f"{task.name}: an answer takes {longest} tokens and at most {budget} can be read")
    common = Counter(e["y"] for e in task.pool).most_common(1)[0][0]
    return {
        "kind": "label" if task.labels else "generate", "source": task.source, "level": task.level,
        "n": len(items), "clusters": len({it["group"] for it in items}), "test": len(task.test),
        "dev": len(task.dev), "pool": len(task.pool), "shots": task.shots,
        "prompt_tokens_mean": sum(lengths) / len(lengths), "prompt_tokens_max": max(lengths),
        "answer_tokens_max": longest, "majority": sum(it["y"] == common for it in items) / len(items),
        "prompt_sha": hashlib.sha256("\0".join(prompts).encode()).hexdigest()[:16], **task.notes,
    }


def batches(prompts: list[str], bs: int) -> list[list[int]]:
    """Prompt indices in batches, longest first to keep padding low."""
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    return [order[i : i + bs] for i in range(0, len(order), bs)]


# LM.generate and pk.general's letter scoring pin their inputs to "cuda"; these two follow the model's input
# device, so the same path runs on a CPU, on one GPU and on a model split over two.
@torch.no_grad()
def first_lines(lm: LM, prompts: list[str], bs: int) -> list[str]:
    """The first line of each prompt's greedy continuation of MAX_NEW_TOKENS tokens."""
    outs = [""] * len(prompts)
    for idx in batches(prompts, bs):
        enc = lm.tok([prompts[k] for k in idx], return_tensors="pt", padding=True).to(lm.model.device)
        gen = lm.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                pad_token_id=lm.tok.pad_token_id)
        texts = lm.tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for k, text in zip(idx, texts, strict=True):
            outs[k] = text.split("\n")[0]
    return outs


@torch.no_grad()
def top_labels(lm: LM, prompts: list[str], labels: tuple[str, ...], bs: int) -> list[str]:
    """For each prompt, the label with the highest next-token logit; `describe` checks each is one token."""
    ids = [lm.tok(" " + label)["input_ids"][0] for label in labels]
    outs = [""] * len(prompts)
    for idx in batches(prompts, bs):
        enc = lm.tok([prompts[k] for k in idx], return_tensors="pt", padding=True).to(lm.model.device)
        best = lm.model(**enc, logits_to_keep=1).logits[:, -1, ids].argmax(-1).tolist()
        for k, b in zip(idx, best, strict=True):
            outs[k] = labels[b]
    return outs


def normalize(s: str) -> str:
    return " ".join(s.casefold().split())


def score(lm: LM, task: Task, items: list[dict], prompts: list[str], bs: int) -> dict:
    """Accuracy on `items` with a 95% bootstrap interval over items, resampled by cluster where the set has one,
    and each item's output, correctness and cluster by id."""
    outs = top_labels(lm, prompts, task.labels, bs) if task.labels else first_lines(lm, prompts, bs)
    ok = {it["id"]: normalize(o) == normalize(it["y"]) for it, o in zip(items, outs, strict=True)}
    ids, groups = list(ok), {it["id"]: it["group"] for it in items}
    acc, lo, hi = paired({i: float(v) for i, v in ok.items()}, ids, groups)
    return {"accuracy": float(acc), "ci95": [float(lo), float(hi)],
            "empty": sum(not o.strip() for o in outs) / len(outs), "items": ok,
            "outputs": dict(zip(ids, outs, strict=True)), "groups": groups}


def compare(student: dict, teacher: dict) -> dict:
    """Teacher minus student accuracy per task, with a paired 95% bootstrap interval over the same clusters.
    Raises unless the two results hold the same tasks scored on the same prompts."""
    if set(student["tasks"]) != set(teacher["tasks"]):
        raise ValueError("the two results hold different tasks: "
                         f"{sorted(set(student['tasks']) ^ set(teacher['tasks']))}")
    out = {}
    for name, s in student["tasks"].items():
        t = teacher["tasks"][name]
        if s["prompt_sha"] != t["prompt_sha"]:
            raise ValueError(f"{name}: the two results were scored on different prompts")
        ids = list(s["items"])
        gap = paired({i: float(t["items"][i]) - float(s["items"][i]) for i in ids}, ids, s["groups"])
        out[name] = {"student": s["accuracy"], "teacher": t["accuracy"], "gap": float(gap[0]),
                     "ci95": [float(gap[1]), float(gap[2])], "n": len(ids), "clusters": s["clusters"],
                     "majority": s["majority"], "prompt_tokens_mean": s["prompt_tokens_mean"], "pool": s["pool"]}
    return out


def load_lm(name: str, dtype: str, device: str, max_memory: str | None, load_4bit: bool) -> LM:
    """The model on `device`, or spread by `max_memory` ("0:6.5GiB,1:13.5GiB") over the devices it names; 4-bit
    weights need bitsandbytes. Raises when a split leaves layers on a device `max_memory` does not name."""
    kwargs = {"dtype": DTYPES[dtype], "device_map": device}
    limits = dict(part.split(":") for part in max_memory.split(",")) if max_memory else {}
    if limits:
        kwargs.update(device_map="auto", max_memory={int(k) if k.isdigit() else k: v for k, v in limits.items()})
    if load_4bit:
        if find_spec("bitsandbytes") is None:
            raise RuntimeError("--load-4bit needs the bitsandbytes package, which is not installed here")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPES[dtype])
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    spilled = {str(d) for d in getattr(model, "hf_device_map", {}).values()} - set(limits)
    if limits and spilled:
        raise RuntimeError(f"{name} does not fit in --max-memory {max_memory}: layers were placed on {spilled}")
    return LM(name, model=model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tasks", default="all", help="names separated by commas; 'all' is every task at its default "
                    "level, and name:level sets a synthetic skill's difficulty (all,mult:2)")
    ap.add_argument("--n", type=int, default=300, help="items per task")
    ap.add_argument("--split", choices=("test", "dev"), default="test", help="dev is for setting levels and "
                    "tuning; no test run reaches its items")
    ap.add_argument("--start", type=int, default=0, help="first item of the split to score; a final evaluation "
                    "starts past the items the task was chosen on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", help="default: runs/phase0/gap-<model>.json, or gap-dev-<model>.json for the dev split")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--device", default="cuda", help="the one device the model sits on, e.g. cuda:1 or cpu")
    ap.add_argument("--max-memory", help='split the model over devices instead, e.g. "0:6.5GiB,1:13.5GiB"')
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build the tasks and prompts and run their guards "
                    "with the tokenizer only; written only to an explicit --out")
    ap.add_argument("--compare", nargs=2, metavar=("STUDENT", "TEACHER"))
    args = ap.parse_args()
    if args.compare:
        student, teacher = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)
        res = {"student": student["model"], "teacher": teacher["model"], "tasks": compare(student, teacher)}
        for name, r in sorted(res["tasks"].items(), key=lambda kv: -kv[1]["gap"]):
            print(f"{name:16} {r['student']:6.1%} -> {r['teacher']:6.1%}  gap {ci((r['gap'], *r['ci95']))}  "
                  f"n={r['n']} in {r['clusters']} clusters  majority {r['majority']:.1%}")
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    if not args.model:
        ap.error("--model is required unless --compare is given")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    specs = [s for part in args.tasks.split(",") for s in ((*SKILLS, *PUBLIC) if part == "all" else (part,))]
    plans = []  # every task is built and checked before the weights load
    for spec in dict.fromkeys(specs):
        task = build_task(spec, args.seed)
        held = getattr(task, args.split)
        items = held[args.start : args.start + args.n]
        if len(items) < args.n:
            raise ValueError(f"{spec}: items {args.start} to {args.start + args.n} were asked for and the "
                             f"{args.split} split holds {len(held)}")
        prompts = fewshot_prompts(task, items, args.seed)
        plans.append((spec, task, items, prompts, describe(tok, task, items, prompts)))
    name = f"gap-{'dev-' if args.split == 'dev' else ''}{args.model.rstrip('/').split('/')[-1].lower()}.json"
    out = Path(args.out) if args.out else (None if args.dry_run else RUNS / "phase0" / name)
    lm = None if args.dry_run else load_lm(args.model, args.dtype, args.device, args.max_memory, args.load_4bit)
    res = {"model": args.model, "dry_run": args.dry_run, "dtype": args.dtype, "load_4bit": args.load_4bit,
           "max_memory": args.max_memory, "seed": args.seed, "split": args.split, "start": args.start,
           "n": args.n, "bs": args.bs, "max_new_tokens": MAX_NEW_TOKENS, "tasks": {}}
    for spec, task, items, prompts, r in plans:
        t1 = time.time()
        if args.dry_run:
            print(f"{spec:16} n={r['n']}  pool={r['pool']}  shots={r['shots']}  prompt tokens "
                  f"{r['prompt_tokens_mean']:.0f} (max {r['prompt_tokens_max']})  answer tokens <= "
                  f"{r['answer_tokens_max']}  majority {r['majority']:.1%}", flush=True)
        else:
            r = {**r, **score(lm, task, items, prompts, args.bs)}
            print(f"{spec:16} {r['accuracy']:6.1%} [{r['ci95'][0]:.1%}, {r['ci95'][1]:.1%}]  n={r['n']} in "
                  f"{r['clusters']} clusters  prompt tokens {r['prompt_tokens_mean']:.0f}  pool={r['pool']}  "
                  f"majority {r['majority']:.1%}  empty {r['empty']:.1%}  ({time.time() - t1:.0f}s)", flush=True)
        res["tasks"][spec] = r
        res["seconds"] = round(time.time() - t0)
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
