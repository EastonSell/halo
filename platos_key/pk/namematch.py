"""How often the 8B's state at a name, turned by the fitted map, is closest to the 1.7B's state at that same name.

The names are the aligned and left-out ones of the published eval, read as `Topic: <name>`. Closest is by cosine, each
side centered on the map's own mean. A random map of the same shape is the control, and `same_last_token` asks the
question only among names that end in the same token, so that spelling alone cannot answer it.

  python -m pk.namematch --data <dataset>/eval/eval.jsonl --map <dataset>/training/map-pk.pt --out runs/names/match.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from pk.evaluate import load_eval
from pk.lm import LM

TEACHER, STUDENT, FRAME = "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-1.7B-Base", "Topic: "


def name_states(model: str, names: list[str], layer: int) -> tuple[torch.Tensor, list[int]]:
    """hidden_states[layer] at each name's last token, and that token. Blocks past layer + 1 are not loaded."""
    lm = LM(model, AutoModelForCausalLM.from_pretrained(
        model, num_hidden_layers=layer + 1, dtype=torch.bfloat16, device_map="cuda"))
    texts = [FRAME + n for n in names]
    ends = [lm.subject_end(t) for t in texts]
    states = lm.keys(texts, ends, [layer], bs=128)[layer]
    return states, [lm.tok(t)["input_ids"][-1] for t in texts]


def matches(turned: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
    """For each row of `turned`, the row of `student` it is closest to."""
    return (F.normalize(turned, dim=-1) @ F.normalize(student, dim=-1).T).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", help="also save the states here")
    args = ap.parse_args()
    _, items = load_eval(args.data)
    split = {i["subject"]: i["split"] for i in items if i["split"] in ("aligned", "control")}
    names = sorted(split)
    m = torch.load(args.map, map_location="cpu", weights_only=True)
    teacher, _ = name_states(TEACHER, names, int(m["teacher_layer"]))
    student, tokens = name_states(STUDENT, names, int(m["student_layer"]))
    teacher, student = teacher - m["teacher_mean"].float(), student - m["student_mean"].float()
    fitted = m["rotation"].float()
    # A QR of the transpose gives `fitted`'s shape with orthonormal rows, as the fitted map has.
    noise = torch.randn(*reversed(fitted.shape), generator=torch.Generator().manual_seed(0))
    maps = {"fitted": fitted, "random": torch.linalg.qr(noise).Q.T}
    rows = torch.arange(len(names))
    by_token = defaultdict(list)
    for i, t in enumerate(tokens):
        by_token[t].append(i)
    shared = [torch.tensor(g) for g in by_token.values() if len(g) > 1]
    n_shared = sum(map(len, shared))
    report = {"names": len(names), "chance": 1 / len(names), "frame": FRAME,
              "same_last_token": {"names": n_shared, "chance": len(shared) / n_shared}}
    for label, rotation in maps.items():
        turned = teacher @ rotation.T
        hit = matches(turned, student) == rows
        report[label] = {"matched": int(hit.sum()), "share": hit.float().mean().item()}
        ok = sum(int((matches(turned[g], student[g]) == torch.arange(len(g))).sum()) for g in shared)
        report["same_last_token"][label] = ok / n_shared
    print(json.dumps(report, indent=1))
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    if args.states:
        torch.save({"names": names, "split": [split[n] for n in names], "teacher": teacher, "student": student,
                    **maps}, args.states)


if __name__ == "__main__":
    main()
