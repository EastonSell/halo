"""Stage 1: reproduce Plato's Key (Hazy Research, 2026-11-25) on our own models.

The idea: factual recall is key -> value. A middle layer builds a "key" at the last token of the subject
("France"); later layers look up the value ("Paris"). One rotation maps a donor model's key into a
recipient model's hidden space:

    z_B = mu_B + s * R (z_A - mu_A),   R = U V^T  from  SVD(Zc_B^T Zc_A),   s = ||Zc_B||_F / ||Zc_A||_F

(orthogonal Procrustes; semi-orthogonal when the widths differ). The post writes the scale as
||Zc_A|| / ||Zc_B||; we use B/A, which is the one that brings donor keys to the recipient's scale.

Swap test: recipient gets "... The capital of Germany is", and at layer l_B its hidden state at the last
token of "Germany" is replaced by the mapped donor key for "France". Success = it answers "Paris".

Reported on held-out test facts, at the layer pair that is best on validation:
  rotated    donor key through the fitted rotation           (post: median 41%, range 34-46%)
  self       recipient's own "France" key, same layer         (post: median 55%)
  random     a random semi-orthogonal map, same means/scale   (control, post: <= 2.2%)
  shuffled   rotation fitted on mismatched fact pairs         (control)
  none       no swap: how often it says "Paris" anyway

  python -m pk.rotate --donor Qwen/Qwen2.5-3B --recipient Qwen/Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from pk.donor import load_donor
from pk.lm import LM, fact_prompts, sweep_layers
from pk.probe import is_correct

def fit_map(ZA: torch.Tensor, ZB: torch.Tensor):
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    U, _, Vt = torch.linalg.svd(B.T @ A, full_matrices=False)  # (dB x dA)
    R = U @ Vt
    s = B.norm() / A.norm()
    return {"R": R, "s": s, "muA": muA, "muB": muB}


def apply_map(m, ZA):
    return m["muB"] + m["s"] * (ZA - m["muA"]) @ m["R"].T


def random_map(m, seed=0):
    g = torch.Generator().manual_seed(seed)
    dB, dA = m["R"].shape
    Q, _ = torch.linalg.qr(torch.randn(max(dA, dB), max(dA, dB), generator=g))
    return dict(m, R=Q[:dB, :dA].contiguous())


def make_pairs(facts, rng):
    """For each fact X, a partner Y of the same relation with a different answer: we ask about Y, swap in X."""
    by_rel = defaultdict(list)
    for i, f in enumerate(facts):
        by_rel[f["relation"]].append(i)
    pairs = []
    for i, f in enumerate(facts):
        cands = [j for j in by_rel[f["relation"]] if facts[j]["object"] != f["object"]]
        if cands:
            pairs.append((i, rng.choice(cands)))
    return pairs


def swap_acc(rec: LM, facts, prompts, positions, pairs, vectors, layer):
    """vectors[i] goes into the prompt of pairs' partner; success = the answer of fact i."""
    ps = [prompts[y] for _, y in pairs]
    sw = [(positions[y], vectors[x]) for x, y in pairs]
    outs = rec.generate(ps, swaps=sw, layer=layer)
    return sum(is_correct(o, facts[x]["object"]) for o, (x, _) in zip(outs, pairs)) / max(1, len(pairs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--recipient", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument(
        "--min-classes",
        type=int,
        default=0,
        help="keep only relations with at least this many distinct answers (a scrambled key can't luck into "
        "the right one). The rotation is still fit on every relation.",
    )
    ap.add_argument("--layers", default=None, help="donor,recipient layer pair to use instead of the sweep")
    args = ap.parse_args()
    tag = f"{args.donor.split('/')[-1]}_to_{args.recipient.split('/')[-1]}".lower()
    if args.min_classes:
        tag += f"-min{args.min_classes}"
    out = Path(args.out or f"runs/rotate-{tag}")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    t0 = time.time()

    facts, prompts, prefixes = fact_prompts(args.seed)
    don = load_donor(args.donor, facts, args.seed)  # runs the donor alone first if it has no cache yet
    rec = LM(args.recipient)
    print(f"donor {args.donor} ({don['n_layers']}L), loaded {args.recipient} ({rec.n_layers}L) in {time.time() - t0:.0f}s")

    known = {args.donor: don["ok"]}
    known[args.recipient] = [is_correct(o, f["object"]) for o, f in zip(rec.generate(prompts), facts)]
    for name, ok in known.items():
        print(f"  {name}: knows {sum(ok)}/{len(facts)} ({time.time() - t0:.0f}s)")
    both = [i for i in range(len(facts)) if known[args.donor][i] and known[args.recipient][i]]
    print(f"  both know {len(both)}")

    # Split facts both know by subject: test 25%, val, train (capped).
    subjects = sorted({facts[i]["subject"] for i in both})
    rng.shuffle(subjects)
    n_test = len(subjects) // 4
    test_s, rest = set(subjects[:n_test]), subjects[n_test:]
    val_s = set(rest[: args.n_val])
    split = {"train": [], "val": [], "test": []}
    for i in both:
        s = facts[i]["subject"]
        split["test" if s in test_s else "val" if s in val_s else "train"].append(i)
    split["train"] = split["train"][: args.max_train]
    if args.min_classes:  # evaluate only on high-variety relations; fit on all
        for k in ("val", "test"):
            split[k] = [i for i in split[k] if facts[i]["n_classes"] >= args.min_classes]
    print("  split:", {k: len(v) for k, v in split.items()})

    if args.layers:
        fixed = tuple(int(x) for x in args.layers.split(","))
        don_layers, rec_layers = [fixed[0]], [fixed[1]]
        if fixed[0] not in don["keys"]:
            raise ValueError(f"donor layer {fixed[0]} is not cached; cached: {sorted(don['keys'])}")
    else:
        don_layers, rec_layers = sorted(don["keys"]), sweep_layers(rec.n_layers)

    idx = sorted(set(split["train"] + split["val"] + split["test"]))
    sub = lambda xs: [xs[i] for i in idx]  # noqa: E731
    pos_r = [rec.subject_end(p) for p in prefixes]
    Kd = {l: don["keys"][l][idx].float() for l in don_layers}
    Kr = rec.keys(sub(prompts), sub(pos_r), rec_layers)
    row = {i: k for k, i in enumerate(idx)}
    print(f"  keys extracted ({time.time() - t0:.0f}s)")

    def K(store, layer, ids):
        return store[layer][[row[i] for i in ids]]

    # Work in local index space of each split for the swap tests.
    def split_data(name):
        ids = split[name]
        fs = [facts[i] for i in ids]
        pr = [prompts[i] for i in ids]
        po = [pos_r[i] for i in ids]
        return ids, fs, pr, po, make_pairs(fs, random.Random(args.seed + 1))

    v_ids, v_facts, v_pr, v_po, v_pairs = split_data("val")
    v_pairs = v_pairs[:400]

    # 1. self-swap per recipient layer (where does the key live at all?)
    self_val = {}
    for lb in rec_layers:
        self_val[lb] = swap_acc(rec, v_facts, v_pr, v_po, v_pairs, K(Kr, lb, v_ids), lb)
    print("  val self-swap by recipient layer:", {l: f"{a:.0%}" for l, a in self_val.items()})

    # 2. rotated, full grid on validation
    grid = {}
    for la in don_layers:
        for lb in rec_layers:
            m = fit_map(K(Kd, la, split["train"]), K(Kr, lb, split["train"]))
            grid[(la, lb)] = swap_acc(rec, v_facts, v_pr, v_po, v_pairs, apply_map(m, K(Kd, la, v_ids)), lb)
        print(f"  val rotated, donor layer {la}:", {lb: f"{grid[(la, lb)]:.0%}" for lb in rec_layers}, f"({time.time() - t0:.0f}s)")
    (la, lb), best_val = max(grid.items(), key=lambda kv: kv[1])
    print(f"  best val: donor L{la} -> recipient L{lb}: {best_val:.1%}")

    # 3. test at the chosen layers
    t_ids, t_facts, t_pr, t_po, t_pairs = split_data("test")
    m = fit_map(K(Kd, la, split["train"]), K(Kr, lb, split["train"]))
    ZA = K(Kd, la, t_ids)
    perm = torch.randperm(len(split["train"]), generator=torch.Generator().manual_seed(7))
    m_shuf = fit_map(K(Kd, la, split["train"])[perm], K(Kr, lb, split["train"]))
    res = {
        "rotated": swap_acc(rec, t_facts, t_pr, t_po, t_pairs, apply_map(m, ZA), lb),
        "self": swap_acc(rec, t_facts, t_pr, t_po, t_pairs, K(Kr, lb, t_ids), lb),
        "random": swap_acc(rec, t_facts, t_pr, t_po, t_pairs, apply_map(random_map(m), ZA), lb),
        "shuffled": swap_acc(rec, t_facts, t_pr, t_po, t_pairs, apply_map(m_shuf, ZA), lb),
    }
    outs = rec.generate([t_pr[y] for _, y in t_pairs])
    res["none"] = sum(is_correct(o, t_facts[x]["object"]) for o, (x, _) in zip(outs, t_pairs)) / len(t_pairs)
    res["retention_vs_self"] = res["rotated"] / res["self"] if res["self"] else None

    # per relation, rotated and the random control
    per_rel = defaultdict(lambda: [0, 0, 0])
    asked = [t_pr[y] for _, y in t_pairs]
    rot_outs = rec.generate(asked, swaps=[(t_po[y], apply_map(m, ZA)[x]) for x, y in t_pairs], layer=lb)
    ZR = apply_map(random_map(m), ZA)
    rnd_outs = rec.generate(asked, swaps=[(t_po[y], ZR[x]) for x, y in t_pairs], layer=lb)
    for o, ro, (x, _) in zip(rot_outs, rnd_outs, t_pairs):
        r = per_rel[t_facts[x]["relation"]]
        r[0] += 1
        r[1] += is_correct(o, t_facts[x]["object"])
        r[2] += is_correct(ro, t_facts[x]["object"])

    summary = {
        "donor": args.donor,
        "recipient": args.recipient,
        "both_know": len(both),
        "split": {k: len(v) for k, v in split.items()},
        "test_pairs": len(t_pairs),
        "layers": {"donor": la, "recipient": lb, "donor_depth": la / don['n_layers'], "recipient_depth": lb / rec.n_layers},
        "val_self_by_layer": self_val,
        "val_grid": {f"{a}->{b}": v for (a, b), v in grid.items()},
        "test": res,
        "test_by_relation": {
            k: {"n": v[0], "rotated": v[1] / v[0], "random": v[2] / v[0]} for k, v in per_rel.items()
        },
        "seconds": time.time() - t0,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in m.items()} | {"la": la, "lb": lb}, out / "map.pt")

    print(f"\nTEST ({len(t_pairs)} swaps)  donor L{la} ({la / don['n_layers']:.0%} depth) -> recipient L{lb} ({lb / rec.n_layers:.0%} depth)")
    for k in ("rotated", "self", "random", "shuffled", "none"):
        print(f"  {k:9} {res[k]:6.1%}")
    for k, v in sorted(summary["test_by_relation"].items(), key=lambda kv: -kv[1]["n"]):
        if v["n"] >= 10:
            print(f"    {k:32} n={v['n']:4} rotated={v['rotated']:5.0%} random={v['random']:5.0%}")
    if res["retention_vs_self"] is not None:
        print(f"  rotated / self = {res['retention_vs_self']:.0%}   (post: median 41% rotated, 55% self, 73% retention)")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
