"""Compute-matched capability distillation on a gap task: data for the arms, and accuracy against GPU time.

Training rows are blocks of six solved examples in the gap task's few-shot layout, drawn with none of the test or
dev keys. Key rows (the activation term's positions) are the same blocks cut at each position that predicts an
answer token of the last example. Every arm runs at a constant learning rate and saves along the way, so each
saved step is the end of a shorter run with the same budget.

  python -m pk.capcurve data --task mult --out /mnt/halo/captask/mult
  python -m pk.capcurve noprefix --task reverse --rows /mnt/halo/captask/reverse/key-rows.jsonl       --out /mnt/halo/captask/reverse/key-rows-noprefix.jsonl
  python -m pk.capcurve pick --capswap /mnt/halo/pk-runs/capswap/mult.json
  python -m pk.capcurve report --dir /mnt/halo/pk-runs/capcurve/mult --checkpoints /mnt/halo/checkpoints       --base /mnt/halo/pk-runs/phase0/gap-qwen3-1.7b-base.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


import numpy as np

from pk.gap import SKILLS, build_task

BLOCK = 6  # solved examples per training row; the eval prompt holds five shots and the question
TRAIN_ROWS = 40000
KEY_ROWS = 20000
BOOT = 2000


def answer_cuts(rows: str) -> list[int]:
    """How many characters of the last example's join and answer each key row of `data` shows: its last line's
    length past the shortest one, which is cut 0. Exact while the task's inputs have one length, as at a fixed level
    of reverse and sort; raises when the lengths span more cuts than an answer has characters."""
    lengths = [len(json.loads(x)["text"].rsplit("\n", 1)[-1])
               for x in Path(rows).read_text(encoding="utf-8").splitlines() if x]
    cuts = [n - min(lengths) for n in lengths]
    if len(set(cuts)) != max(cuts) + 1:
        raise ValueError(f"key-row cuts {sorted(set(cuts))} are not one run from 0: the inputs differ in length")
    return cuts


def cmd_data(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    task = build_task(args.task, 0)
    banned = {e["key"] for e in task.test + task.dev}
    skill, rng = SKILLS[args.task], random.Random(f"capcurve:{args.task}:{args.seed}")

    def draw():
        while True:
            x, y, key = skill.draw(rng, task.level)
            if key not in banned:
                return x, y

    def block():
        return [draw() for _ in range(BLOCK)]

    with (out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for _ in range(TRAIN_ROWS):
            text = task.sep.join(f"{x}{task.join}{y}" for x, y in block())
            fh.write(json.dumps({"messages": [{"role": "assistant", "content": text}]}) + "\n")
    with (out / "key-rows.jsonl").open("w", encoding="utf-8") as fh:
        for _ in range(KEY_ROWS):
            ex = block()
            head = task.sep.join(f"{x}{task.join}{y}" for x, y in ex[:-1]) + task.sep + ex[-1][0]
            answer = task.join + ex[-1][1]
            cut = rng.randrange(len(answer))  # 0 ends at the input, the position predicting the separator
            fh.write(json.dumps({"text": head + answer[:cut]}) + "\n")
    (out / "data.json").write_text(json.dumps({"task": args.task, "level": task.level, "train_rows": TRAIN_ROWS,
                                               "key_rows": KEY_ROWS, "block": BLOCK, "banned_keys": len(banned),
                                               "seed": args.seed}, indent=1), encoding="utf-8")
    print(f"{TRAIN_ROWS} training rows and {KEY_ROWS} key rows, none with a test or dev key -> {out}")


def pick(capswap: dict) -> tuple[int, int, str]:
    """The layer pair whose Procrustes write gains most over the student, and whether it clears its random-map
    control: (teacher layer, student layer, verdict)."""
    c = capswap["conditions"]
    pairs = [k.split()[1] for k in c if k.startswith("procrustes")]
    best = max(pairs, key=lambda p: c[f"procrustes {p}"]["minus_student"]["value"])
    gain, ctrl = c[f"procrustes {best}"]["minus_student"], c[f"random {best}"]["accuracy"]
    verdict = "passes" if gain["low"] > 0 and c[f"procrustes {best}"]["accuracy"] > ctrl else "fails"
    lt, ls = map(int, best.split(">"))
    return lt, ls, verdict


def cmd_pick(args) -> None:
    lt, ls, verdict = pick(json.loads(Path(args.capswap).read_text(encoding="utf-8")))
    print(f"{lt} {ls} {verdict}")


def _paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    draws = d[np.random.default_rng(0).integers(0, len(d), (BOOT, len(d)))].mean(1)
    return {"value": float(d.mean()), "low": float(np.percentile(draws, 2.5)),
            "high": float(np.percentile(draws, 97.5)), "n": int(len(d))}


def _items(path: Path, task: str) -> dict:
    return json.loads(path.read_text())["tasks"][task]["items"]


def comparisons(root: Path, arms: list[str], base: Path | None, task: str) -> tuple[dict, list[str]]:
    """Each arm's per-item accuracy averaged over its second-half checkpoints (steps past half its last one), paired
    against the base student and against the sft arm on the same items."""
    late = {}
    for arm in arms:
        files = {int(f.stem.rsplit("-", 1)[1]): f for f in root.glob(f"{arm}-*.json")}
        if files:
            steps = [k for k in files if k > max(files) / 2]
            scored = [_items(files[k], task) for k in steps]
            keys = sorted(scored[0])
            late[arm] = (keys, np.array([[float(sc[k]) for k in keys] for sc in scored]).mean(0), steps)
    ref = {"base": None, "sft": late.get("sft")}
    if base:
        b = _items(base, task)
        ref["base"] = (sorted(b), np.array([float(b[k]) for k in sorted(b)]), [])
    res, lines = {}, ["", "Per item, averaged over each arm's second-half checkpoints, paired on the same items "
                      "(95% item bootstrap):"]
    for arm, (keys, acc, steps) in late.items():
        res[arm] = {"late_steps": sorted(steps), "late_accuracy": float(acc.mean())}
        cells = [f"{arm:7s} {100 * acc.mean():5.1f}%"]
        for name, r in ref.items():
            if r is None or name == arm:
                continue
            assert r[0] == keys, f"{arm} and {name} were scored on different items"
            d = _paired(acc, r[1])
            res[arm][f"minus_{name}"] = d
            cells.append(f"minus {name} {100 * d['value']:+5.1f} [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]")
        lines.append("   ".join(cells))
    return res, lines


def cmd_report(args) -> None:
    """Accuracy of every scored checkpoint against the GPU seconds it took: the arm's mean seconds per step times
    the step, plus its start-up (model loads and the key targets) once."""
    root, ckpts = Path(args.dir), Path(args.checkpoints)
    res, lines = {}, ["Compute-matched arms: accuracy on the gap test items against GPU minutes "
                      "(steps x seconds per step, plus start-up). 95% interval over items.", ""]
    for arm_dir in sorted(p for p in ckpts.iterdir() if p.name.startswith(args.prefix)):
        arm = arm_dir.name.removeprefix(args.prefix)
        timing = json.loads((arm_dir / "timing.json").read_text()) if (arm_dir / "timing.json").exists() else {}
        per_step = timing.get("seconds_per_step")
        start = timing.get("startup_seconds", 0.0)
        points = []
        for f in sorted(root.glob(f"{arm}-*.json"), key=lambda p: int(p.stem.rsplit("-", 1)[1])):
            step = int(f.stem.rsplit("-", 1)[1])
            t = json.loads(f.read_text())["tasks"]
            acc = next(iter(t.values()))
            minutes = (start + step * per_step) / 60 if per_step else None
            points.append({"step": step, "gpu_minutes": minutes, "accuracy": acc["accuracy"], "ci95": acc["ci95"]})
        res[arm] = {"timing": timing, "points": points}
        lines.append(f"{arm}: {per_step and f'{per_step:.3f}'} s/step, start-up {start:.0f} s")
        for p in points:
            m = f"{p['gpu_minutes']:6.1f}" if p["gpu_minutes"] is not None else "     ?"
            lines.append(f"   step {p['step']:5d}  {m} min  {100 * p['accuracy']:5.1f}% "
                         f"[{100 * p['ci95'][0]:.1f}, {100 * p['ci95'][1]:.1f}]")
    paired, more = comparisons(root, list(res), Path(args.base) if args.base else None,
                               args.prefix.split("-")[1])
    res = {"arms": res, "paired": paired}
    lines += more
    (root / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (root / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_noprefix(args) -> None:
    """The key rows that show none of the last example's answer: cut at or before its first character."""
    join = len(build_task(args.task, 0).join)
    rows = [x for x in Path(args.rows).read_text(encoding="utf-8").splitlines() if x]
    kept = [x for x, cut in zip(rows, answer_cuts(args.rows), strict=True) if cut <= join]
    Path(args.out).write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"kept {len(kept)} of {len(rows)} key rows (cut <= {join})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--task", default="mult")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pick")
    p.add_argument("--capswap", required=True)
    n = sub.add_parser("noprefix")
    n.add_argument("--task", required=True)
    n.add_argument("--rows", required=True)
    n.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--dir", required=True)
    r.add_argument("--checkpoints", required=True)
    r.add_argument("--prefix", default="cap-mult-")
    r.add_argument("--base", help="the base student's pk.gap scores on the same test items")
    args = ap.parse_args()
    {"data": cmd_data, "pick": cmd_pick, "noprefix": cmd_noprefix, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
