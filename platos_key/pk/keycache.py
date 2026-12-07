"""Precomputed key-alignment targets for Halo's key_alignment_targets, written by Halo's save_key_alignment_targets so
the trainer checks them against the rows, map, student and tokenizer before it reads them.

  absolute      the mapped teacher state, z = mu_S + s (h_T - mu_T) R^T: what the trainer builds from a live teacher
  shuffled      the absolute targets moved between rows by a seeded derangement: every row gets another row's target,
                with the same set of targets and the same spread; --match-cut deranges only among rows cut at the
                same character of the last example, so each target keeps its position's role (the matched control)
  differential  the student's own base state plus the mapped change the taught teacher made over its base,
                h_S0 + alpha s (h_T1 - h_T0) R^T: only what the teacher learned moves the student

  python -m pk.keycache absolute --teacher Qwen/Qwen3-8B-Base --map /mnt/halo/key/cap-reverse-30-23.pt \
      --rows /mnt/halo/captask/reverse/key-rows.jsonl --out /mnt/halo/keycache/reverse-absolute.pt
  python -m pk.keycache shuffled --source /mnt/halo/keycache/reverse-absolute.pt --map ... --rows ... --out ...
  python -m pk.keycache differential --teacher /mnt/halo/twoteach/teacher-a --base-teacher Qwen/Qwen3-8B-Base \
      --map /mnt/halo/key/map-pk.pt --rows /mnt/halo/twoteach/align-rows.jsonl --out ...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from halo.trainers.distillation.key_alignment import (
    KeyAlignmentTargets,
    build_key_alignment_targets,
    last_token_states,
    load_key_alignment_map,
    load_key_alignment_targets,
    save_key_alignment_targets,
)

from pk.capcurve import answer_cuts

STUDENT = "Qwen/Qwen3-1.7B-Base"
ROWS_PER_FORWARD = 64


def model(name: str):
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()


def absolute(teacher: str, key_map, rows: str, student_tok) -> KeyAlignmentTargets:
    t = model(teacher)
    out = build_key_alignment_targets(rows, key_map, teacher=t, teacher_tokenizer=AutoTokenizer.from_pretrained(teacher),
                                      student_tokenizer=student_tok, device=torch.device("cuda"))
    del t
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def student_states(student: str, alignment: KeyAlignmentTargets) -> torch.Tensor:
    s = model(student)
    rows = alignment.student_rows
    states = torch.cat([last_token_states(s, rows[i:i + ROWS_PER_FORWARD], alignment.student_layer,
                                          torch.device("cuda")).float().cpu()
                        for i in range(0, len(rows), ROWS_PER_FORWARD)])
    del s
    torch.cuda.empty_cache()
    return states


def derangement(n: int, seed: int) -> torch.Tensor:
    """index[i] != i for every i: a random cycle through all rows."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    index = torch.empty(n, dtype=torch.long)
    index[order] = order.roll(-1)
    return index


def matched_derangement(rows: str, seed: int) -> torch.Tensor:
    """A derangement within each group of rows sharing an answer cut."""
    cuts = answer_cuts(rows)
    index = torch.arange(len(cuts))
    for cut in sorted(set(cuts)):
        members = torch.tensor([i for i, c in enumerate(cuts) if c == cut])
        if len(members) < 2:
            raise ValueError(f"only one key row is cut at {cut}: it has no other row to take a target from")
        index[members] = members[derangement(len(members), seed + cut)]
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["absolute", "shuffled", "differential"])
    ap.add_argument("--map", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default=STUDENT)
    ap.add_argument("--teacher", help="absolute and differential: the (taught) teacher")
    ap.add_argument("--base-teacher", help="differential: the teacher before it was taught")
    ap.add_argument("--alpha", type=float, default=1.0, help="differential: scale of the mapped teacher change")
    ap.add_argument("--source", help="shuffled: an absolute targets file to derange")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--match-cut", action="store_true", help="shuffled: derange within rows of the same answer cut")
    args = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.student)
    key_map = load_key_alignment_map(args.map)
    info = {"kind": args.kind, "map": args.map, "rows": args.rows, "student": args.student}
    if args.kind == "absolute":
        alignment = absolute(args.teacher, key_map, args.rows, tok)
        info["teacher"] = args.teacher
    elif args.kind == "shuffled":
        source = load_key_alignment_targets(args.source, dataset=args.rows, key_map=args.map,
                                            student_model=args.student, student_tokenizer=tok,
                                            student_config=AutoConfig.from_pretrained(args.student))
        index = (matched_derangement(args.rows, args.seed) if args.match_cut
                 else derangement(len(source.student_rows), args.seed))
        alignment = dataclasses.replace(source, targets=source.targets[index], kind="shuffled")
        info |= {"source": args.source, "seed": args.seed, "match_cut": args.match_cut}
    else:
        taught = absolute(args.teacher, key_map, args.rows, tok)
        base = absolute(args.base_teacher, key_map, args.rows, tok)
        own = student_states(args.student, taught)
        # mu_S and mu_T cancel in the difference of two mapped states.
        targets = own + args.alpha * (taught.targets - base.targets)
        spread = (targets - targets.mean(0)).pow(2).sum(-1).mean().item()
        alignment = dataclasses.replace(taught, targets=targets, spread=spread, kind="differential")
        info |= {"teacher": args.teacher, "base_teacher": args.base_teacher, "alpha": args.alpha,
                 "mean_change_norm": (taught.targets - base.targets).norm(dim=-1).mean().item(),
                 "mean_own_norm": own.norm(dim=-1).mean().item()}
    save_key_alignment_targets(args.out, alignment, dataset=args.rows, key_map=args.map, student_model=args.student,
                               student_tokenizer=tok)
    info |= {"spread": alignment.spread, "rows_n": len(alignment.student_rows), "seconds": round(time.time() - t0, 1),
             "bytes": Path(args.out).stat().st_size}
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
