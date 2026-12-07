"""Fit the Plato's Key map that Halo's key-alignment loss reads (TeacherDistillationConfig.key_alignment_map).

One rotation (pk.rotate.fit_map), pooled over the plain frames of pk.lm.FRAMES ("Tell me about <name>", ...), from
the donor's state after block 15 to the recipient's after block 7 at the name's last token. It is fit on the taught
entities pk.keyexp lists, never on an aligned or control entity; 5% of the fit names are held out to report how well
it predicts unseen entities, in Halo's loss unit (1 = no better than the recipient states' mean). A random
semi-orthogonal map with the same means and scale is saved beside it as the control. Rows where either model puts a
massive activation (a state over --max-norm times that model's median norm, e.g. "VVVVVV") are dropped from the fit
and from the alignment rows, since one of them can hold most of the squared error.

  python -m pk.keymap --out /mnt/halo/key      # on Modal: both models on one H100

Writes <out>/map-pk.pt, <out>/map-random.pt, <out>/map-fit.json and <out>/align-rows.jsonl (the rows Halo reads).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch

from pk.catalogue import DATA
from pk.donor import frame_keys
from pk.lm import FRAMES, LM
from pk.rotate import apply_map, fit_map, random_map


def halo_map(m: dict, la: int, lb: int) -> dict:
    """pk.rotate's map in the field names Halo's load_key_alignment_map reads."""
    return {"teacher_mean": m["muA"].cpu(), "student_mean": m["muB"].cpu(), "scale": m["s"].cpu(),
            "rotation": m["R"].cpu(), "teacher_layer": la, "student_layer": lb}


def residual(m: dict, A: torch.Tensor, B: torch.Tensor) -> float:
    """Mean squared error of the mapped donor states, in units of the recipient states' spread (Halo's loss unit)."""
    return ((apply_map(m, A) - B) ** 2).sum(-1).mean().item() / ((B - B.mean(0)) ** 2).sum(-1).mean().item()


def ordinary(*states: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Rows where no model's state norm exceeds max_norm times that model's median."""
    return torch.stack([(x.norm(dim=-1) <= max_norm * x.norm(dim=-1).median()) for x in states]).all(0)


def states(model: str, layer: int, names: list[str], texts: list[str]) -> tuple[dict, torch.Tensor]:
    """The model's frame states of `names` and its last-token states of `texts`, then frees the model."""
    lm = LM(model)
    frames = frame_keys(lm, names, layer, bs=256)
    rows = lm.keys(texts, [lm.subject_end(t) for t in texts], [layer], bs=256)[layer]
    sink = {fr: torch.tensor([lm.subject_end(fr + n) == 0 for n in names]) for fr in FRAMES}
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return {"frames": frames, "sink": sink}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--recipient", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--layers", default="15,7")
    ap.add_argument("--names", default=str(DATA / "key" / "fit-names.json"))
    ap.add_argument("--align-rows", default=str(DATA / "key" / "align-rows.jsonl"),
                    help="the alignment rows; rows past --max-norm are dropped and the rest written to <out>")
    ap.add_argument("--max-norm", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    la, lb = map(int, args.layers.split(","))
    names = json.loads(Path(args.names).read_text(encoding="utf-8"))
    texts = [json.loads(x)["text"] for x in Path(args.align_rows).read_text(encoding="utf-8").splitlines() if x]
    held = set(random.Random(args.seed).sample(range(len(names)), len(names) // 20))

    don, don_rows = states(args.donor, la, names, texts)
    rec, rec_rows = states(args.recipient, lb, names, texts)
    split = {"fit": ([], []), "held": ([], [])}
    for fr in FRAMES:
        for part, keep in (("fit", [k not in held for k in range(len(names))]),
                           ("held", [k in held for k in range(len(names))])):
            keep = torch.tensor(keep) & ~rec["sink"][fr]  # a one-token name at the start sits on the attention sink
            keep &= ordinary(don["frames"][fr], rec["frames"][fr], max_norm=args.max_norm)
            split[part][0].append(don["frames"][fr][keep])
            split[part][1].append(rec["frames"][fr][keep])
    (A, B), (A_held, B_held) = ((torch.cat(a).cuda(), torch.cat(b).cuda()) for a, b in split.values())
    kept = ordinary(don_rows, rec_rows, max_norm=args.max_norm)
    texts = [t for t, k in zip(texts, kept.tolist(), strict=True) if k]
    don_rows, rec_rows = don_rows[kept].cuda(), rec_rows[kept].cuda()
    m = fit_map(A, B)
    r = {k: v.cuda() for k, v in random_map({k: v.cpu() for k, v in m.items()}, seed=args.seed).items()}
    report = {
        "donor": args.donor, "recipient": args.recipient, "layers": [la, lb], "frames": list(FRAMES),
        "names": len(names), "rows_fit": len(A), "rows_held": len(A_held), "align_rows": len(texts),
        "align_rows_dropped": int((~kept).sum()), "max_norm": args.max_norm,
        "residual_fit": residual(m, A, B), "residual_held": residual(m, A_held, B_held),
        "residual_held_random": residual(r, A_held, B_held),
        "residual_align_rows": residual(m, don_rows, rec_rows),
        "residual_align_rows_random": residual(r, don_rows, rec_rows),
    }
    print(json.dumps(report, indent=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(halo_map(m, la, lb), out / "map-pk.pt")
    torch.save(halo_map(r, la, lb), out / "map-random.pt")
    (out / "map-fit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    rows = "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts)
    (out / "align-rows.jsonl").write_text(rows, encoding="utf-8")


if __name__ == "__main__":
    main()
