"""The pre-registered analysis of competition/FREEZE.md: F's primary endpoint, the secondary comparisons, the gates and
the submission rule, read from the scored results under runs/eval and runs/general. An arm missing a result is left
out of the tables that need it, and the verdict says what is missing.

  python -m pk.final      # -> runs/final/report.txt, runs/final/summary.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pk.bootstrap import ci, did, paired
from pk.catalogue import DATA
from pk.evaluate import load_eval
from pk.general import compare
from pk.knowledge import RUNS

BASE = "qwen3-1.7b-base"
ARMS = ("f", "b", "a", "c", "d", "e3", "e2", "e")  # e, e2: superseded text arms, rows cut mid-sentence or on questions
TEXT_ARMS = ("e3", "e2")  # compared with F on the aligned items their own text leaves unnamed
OUT = RUNS / "final"
GATES = {"mean": -0.010, "mmlu": -0.020, "triviaqa": -0.025}  # against base
KNOWN_GATE = -0.020  # against arm a, on dev held-out facts the base knows
EMPTY_LIMIT = 0.01  # share of answers with an empty first line an arm may give in any scored set
REPLAY_AUDIT = RUNS / "audit-key-replay.json"  # pk.audit of F's training file against key-eval


def arm_tag(arm: str) -> str | None:
    """The arm's latest scored checkpoint, key-<arm>-<step>; key-<arm>-eos-<step> belongs to the arm "<arm>-eos"."""
    prefix = f"key-{arm}-"
    steps = {p: p.name[len(prefix):].removesuffix("-key-eval") for p in RUNS.glob(f"eval/{prefix}*-key-eval")}
    found = sorted((p for p, step in steps.items() if step.isdigit()), key=lambda p: int(steps[p]))
    return found[-1].name.removesuffix("-key-eval") if found else None


def read_scores(tag: str, stem: str) -> dict[str, dict] | None:
    p = RUNS / "eval" / f"{tag}-{stem}" / "seed0.json"
    return {it["id"]: it for it in json.loads(p.read_text(encoding="utf-8"))["items"]} if p.exists() else None


def general_file(tag: str) -> Path:
    return RUNS / "general" / ("base.json" if tag == BASE else f"{tag}.json")


def empty_answers(tag: str) -> dict[str, float]:
    """Per scored set, the share of answers whose first line is empty: a model that learned to stop early."""
    out = {}
    for stem in ("key-eval", "key-eval-fresh", "dev"):
        scored = read_scores(tag, stem)
        if scored:
            answers = [o for it in scored.values() for o in it["outputs"]]
            out[stem] = sum(not o.split("\n")[0].strip() for o in answers) / len(answers)
    if general_file(tag).exists():
        out.update(json.loads(general_file(tag).read_text(encoding="utf-8")).get("empty_answers", {}))
    return out


def gate_line(arm: str, tag: str, dev_a: dict | None, known: list[str], dev_qid: dict[str, str],
              empty: dict[str, float], panel: Path | None = None) -> tuple[str, dict | None]:
    """F's gates for one arm (FREEZE.md): its report line, and its gate record, None when the arm's general panel or
    dev scores, or arm a's dev scores, are missing. panel: another general-panel file of the same checkpoint."""
    gp, dv = panel or general_file(tag), read_scores(tag, "dev")
    if not gp.exists() or dv is None or dev_a is None:
        return f"{arm:4} missing {'general panel' if not gp.exists() else 'dev scores'}", None
    cmp = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (general_file(BASE), gp)))
    deltas = {"mean": float(np.mean([r["delta"] for r in cmp.values()])), **{t: cmp[t]["delta"] for t in cmp}}
    k = paired({i: dv[i]["fewshot"] - dev_a[i]["fewshot"] for i in known}, known, dev_qid)
    ok = {g: bool(deltas[g] >= lim) for g, lim in GATES.items()}
    ok |= {"known": bool(k[0] >= KNOWN_GATE), "answers": max(empty.values()) <= EMPTY_LIMIT}
    tasks = " ".join(f"{t} {100 * cmp[t]['delta']:+.1f} [{100 * cmp[t]['ci95'][0]:+.1f}, "
                     f"{100 * cmp[t]['ci95'][1]:+.1f}]" for t in cmp)
    line = (f"{arm:4} mean {100 * deltas['mean']:+.1f}  known-vs-a {ci(k)}  {tasks}  "
            f"-> {'PASS' if all(ok.values()) else 'FAIL ' + ','.join(g for g, v in ok.items() if not v)}")
    return line, {"deltas": deltas, "known_minus_a": [float(v) for v in k], "pass": ok}


def replay_audit_sensitivity(say, summary, change, aligned, control, qid, arms=("f", "b"), posthoc=True):
    """Each arm's (aligned - control) change on few-shot prompts with the items the replay audit flags left out, beside
    the primary on all items, which stays the comparison. Post hoc for F and b, added after they were scored; fixed
    before training for the natural-facts arms (posthoc False)."""
    audited = {it["id"]: it for it in json.loads(REPLAY_AUDIT.read_text(encoding="utf-8"))["items"]}
    scored = aligned + control
    fact = [i for i in scored if audited[i]["fact"]]
    named = {i for i in scored if audited[i]["subject"]}
    say(f"== {'POST HOC: ' if posthoc else ''}replay audit of F's training file (train-key-replay.jsonl) against key-eval")
    say(f"a training row names subject and answer: aligned {[i for i in fact if i in aligned]}, "
        f"control {[i for i in fact if i in control]}; a row names the subject: "
        f"aligned {len(named & set(aligned))}, control {len(named & set(control))}")
    say("the primary stays F's key-eval few-shot change on all items; these subsets are sensitivity checks")
    subsets = (("all items", scored),
               ("without control fact hits", [i for i in scored if not (i in control and i in fact)]),
               ("without any fact hit", [i for i in scored if i not in fact]),
               ("subject named in no row", [i for i in scored if i not in named]),
               ("subject named in a row", [i for i in scored if i in named]))
    is_aligned = set(aligned)
    for stem in ("key-eval", "key-eval-fresh"):
        say(f"{stem + ', fewshot':31} {'n':>5} " + " ".join(f"{'F' if a == 'f' else a:>22}" for a in arms))
        for label, sel in subsets:
            al, co = [i for i in sel if i in is_aligned], [i for i in sel if i not in is_aligned]
            row = []
            for arm in arms:
                x = change(arm, stem, "fewshot")
                est = did(x, al, co, qid) if x else None
                if est is not None:
                    summary[f"posthoc_replay_audit/{stem}/fewshot/{arm}/{label}"] = [float(v) for v in est]
                row.append(f"{ci(est) if est is not None else '':>22}")
            say(f"{label:31} {len(sel):5} {' '.join(row)}")


def main():
    _, items = load_eval(str(DATA / "eval" / "key-eval.jsonl"))
    qid = {it["id"]: it["subject_qid"] for it in items}
    rel = {it["id"]: it["relation"] for it in items}
    aligned = [it["id"] for it in items if it["split"] == "aligned"]
    control = [it["id"] for it in items if it["split"] == "control"]
    is_aligned = set(aligned)
    tags = {"base": BASE, **{arm: arm_tag(arm) for arm in ARMS}}
    tags = {k: v for k, v in tags.items() if v}
    res = {(arm, stem): read_scores(tag, stem) for arm, tag in tags.items() for stem in ("key-eval", "key-eval-fresh")}
    lines, summary = [], {"tags": tags}

    def say(s=""):
        lines.append(s)
        print(s)

    def change(arm, stem, fmt, minus="base"):
        a, b = res.get((arm, stem)), res.get((minus, stem))
        return None if a is None or b is None else {i: a[i][fmt] - b[i][fmt] for i in a}

    def slices(sel):
        return (("ALL", sel), ("film_director", [i for i in sel if rel[i] == "film_director"]),
                ("ALL but film_director", [i for i in sel if rel[i] != "film_director"]))

    say(f"arms: {tags}")
    say(f"aligned {len(aligned)} items, control {len(control)}")
    say()
    for stem in ("key-eval", "key-eval-fresh"):
        for fmt in ("fewshot", "zeroshot"):
            label = "PRIMARY " if (stem, fmt) == ("key-eval", "fewshot") else ""
            say(f"== {label}{stem}, {fmt}: (aligned - control) change against base, donor-only facts")
            say(f"{'arm':4} {'ALL':>22} {'film_director':>22} {'ALL but film':>22}")
            for arm in ARMS:
                x = change(arm, stem, fmt)
                if x is None:
                    continue
                ests = [did(x, [i for i in s if i in is_aligned], [i for i in s if i not in is_aligned], qid)
                        for _, s in slices(aligned + control)]
                summary[f"{stem}/{fmt}/{arm}"] = [float(v) for v in ests[0]]
                say(f"{arm:4} " + " ".join(f"{ci(e):>22}" for e in ests))
            say()

    say("== F against b (seed spread) and F, b pooled against a: difference in the (aligned - control) change")
    for stem in ("key-eval", "key-eval-fresh"):
        for fmt in ("fewshot", "zeroshot"):
            f_b = change("f", stem, fmt, minus="b")
            if f_b is not None:
                say(f"{stem:15} {fmt:9} F - b {ci(did(f_b, aligned, control, qid))}")
            f, b, a = (res.get((arm, stem)) for arm in "fba")
            if f and b and a:
                pooled = {i: (f[i][fmt] + b[i][fmt]) / 2 - a[i][fmt] for i in a}
                est = did(pooled, aligned, control, qid)
                summary[f"{stem}/{fmt}/pooled_fb_minus_a"] = [float(v) for v in est]
                say(f"{stem:15} {fmt:9} (F+b)/2 - a {ci(est)}")
    say()

    for arm in TEXT_ARMS:
        path = RUNS / "teacher-text" / f"leaks-{arm}.json"
        if arm not in tags or not path.exists():
            continue
        leaks = json.loads(path.read_text(encoding="utf-8"))
        clean = [i for i in aligned if not leaks["items"][i]]
        named = set(leaks["control_named"])
        kept = [i for i in control if i not in named]
        say(f"== {arm} against F on the {len(clean)} aligned items its text leaves unnamed (it names the gold of "
            f"{len(aligned) - len(clean)}; controls: all, then without the {len(named)} it names)")
        for stem in ("key-eval", "key-eval-fresh"):
            for fmt in ("fewshot", "zeroshot"):
                e_f, e, f = change(arm, stem, fmt, minus="f"), change(arm, stem, fmt), change("f", stem, fmt)
                if e_f is None:
                    continue
                est = did(e_f, clean, control, qid)
                summary[f"{stem}/{fmt}/{arm}_minus_f_leakfree"] = [float(v) for v in est]
                say(f"{stem:15} {fmt:9} {arm} - F {ci(est)}  without named controls {ci(did(e_f, clean, kept, qid))}")
                say(f"{'':25} {arm} alone {ci(did(e, clean, control, qid))}  F alone {ci(did(f, clean, control, qid))}"
                    f"  {arm} on leaked items {ci(did(e, [i for i in aligned if leaks['items'][i]], control, qid))}")
        say()

    say("== per relation (exploratory), key-eval 3-shot, (aligned - control) change against base")
    say(f"{'relation':24} {'n':>5} {'F':>22} {'b':>22}")
    by_rel = defaultdict(list)
    for i in aligned + control:
        by_rel[rel[i]].append(i)
    xf, xb = change("f", "key-eval", "fewshot"), change("b", "key-eval", "fewshot")
    for r, sel in sorted(by_rel.items(), key=lambda kv: -len(kv[1])):
        al, co = [i for i in sel if i in is_aligned], [i for i in sel if i not in is_aligned]
        if al and co and xf:
            say(f"{r:24} {len(sel):5} {ci(did(xf, al, co, qid)):>22} {ci(did(xb, al, co, qid)) if xb else '':>22}")
    say()

    st_p, pr_p = RUNS / "diagnose" / "storage.json", RUNS / "diagnose" / "storage-prior.json"
    if st_p.exists() and pr_p.exists():
        st, pr = (json.loads(p.read_text(encoding="utf-8")) for p in (st_p, pr_p))
        say("== by storage beyond the prior (base's rank of the gold among 50, own prompt vs another entity's)")
        buckets = (("own prompt lifts gold to first", lambda i: st[i]["rank"] == 1 and pr[i]["rank"] > 1),
                   ("gold first either way", lambda i: st[i]["rank"] == 1 and pr[i]["rank"] == 1),
                   ("gold not first", lambda i: st[i]["rank"] > 1))
        for lab, keep in buckets:
            sel = [i for i in aligned + control if i in st and i in pr and keep(i)]
            al, co = [i for i in sel if i in is_aligned], [i for i in sel if i not in is_aligned]
            row = " ".join(f"{arm} {ci(did(change(arm, 'key-eval', 'fewshot'), al, co, qid))}"
                           for arm in ("f", "b", "d") if change(arm, "key-eval", "fewshot"))
            say(f"{lab:31} n={len(sel):5} {row}")
        say()

    say(f"== empty answers (share of answers whose first line is empty; over {EMPTY_LIMIT:.0%} anywhere fails)")
    empty = {arm: empty_answers(tag) for arm, tag in tags.items()}
    for arm, shares in empty.items():
        say(f"{arm:4} " + "  ".join(f"{stem} {share:.1%}" for stem, share in shares.items()))
    say()

    say("== gates (point estimates; general panel against base, known held-out facts against arm a)")
    _, dev = load_eval(str(DATA / "eval" / "dev.jsonl"))
    dev_qid = {it["id"]: it["subject_qid"] for it in dev}
    known = [it["id"] for it in dev if it["split"] == "heldout" and it.get("recipient_known") == 1]
    dev_a = read_scores(tags["a"], "dev") if "a" in tags else None
    passes = {}
    for arm in ARMS:
        if arm not in tags:
            continue
        line, record = gate_line(arm, tags[arm], dev_a, known, dev_qid, empty[arm])
        say(line)
        if record is not None:
            passes[arm] = all(record["pass"].values())
            summary[f"gates/{arm}"] = record
    say()

    primary = summary.get("key-eval/fewshot/f")
    if primary is None:
        say("VERDICT: F's key-eval scores are missing")
    else:
        verdict = "success" if primary[1] > 0 else "FAILED REPLICATION (interval includes 0)"
        say(f"PRIMARY: F {ci(primary)} -> {verdict}")
    chosen = next((arm for arm in ("f", "b", "a") if passes.get(arm)), None)
    say(f"SUBMISSION RULE: {('arm ' + chosen + ' (' + tags[chosen] + ')') if chosen else 'no arm passes its gates'}")
    summary["primary_success"] = bool(primary and primary[1] > 0)
    summary["submit"] = tags.get(chosen) if chosen else None

    if REPLAY_AUDIT.exists():
        say()
        replay_audit_sensitivity(say, summary, change, aligned, control, qid)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
