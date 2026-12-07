"""Run a donor model alone and cache what the later stages need from it.

Per fact, with the fixed 3-shot prompts: whether the donor answers it, and its key at each sweep layer. With
--frames-layer: per subject, its key at that layer when read in each plain frame (pk.lm.FRAMES). A donor too large
to share the GPU with the recipient (Qwen3-8B on 16 GB) runs here on its own, on this machine or on Modal
(modal_jobs/pk_job.py).

  python -m pk.donor --model Qwen/Qwen3-8B-Base
  python -m pk.donor --model Qwen/Qwen3-8B-Base --frames-layer 15
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from pk.lm import FRAMES, LM, fact_prompts, sweep_layers
from pk.probe import is_correct


def cache_path(model: str, root: str = "runs") -> Path:
    return Path(root) / f"donor-{model.split('/')[-1].lower()}" / "cache.pt"


def build_cache(model: str, seed: int = 0, bs: int = 48) -> dict:
    t0 = time.time()
    facts, prompts, prefixes = fact_prompts(seed)
    lm = LM(model)
    ok = [is_correct(o, f["object"]) for o, f in zip(lm.generate(prompts, bs=bs), facts)]
    print(f"  {model}: knows {sum(ok)}/{len(facts)} ({time.time() - t0:.0f}s)")
    layers = sweep_layers(lm.n_layers)
    keys = lm.keys(prompts, [lm.subject_end(p) for p in prefixes], layers, bs=bs)
    print(f"  keys at layers {layers} ({time.time() - t0:.0f}s)")
    cache = {
        "model": model,
        "n_layers": lm.n_layers,
        "seed": seed,
        "ids": [f["id"] for f in facts],
        "ok": ok,
        "keys": {l: k.half() for l, k in keys.items()},
    }
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def load_donor(model: str, facts: list[dict], seed: int) -> dict:
    """The donor's cached answers and keys for `facts` (in that order); builds and saves the cache if missing."""
    path = cache_path(model)
    if path.exists():
        cache = torch.load(path)
    else:
        cache = build_cache(model, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, path)
    if cache["ids"] != [f["id"] for f in facts]:
        raise ValueError(f"{path} was built for another fact list (seed {cache['seed']}); delete it to rebuild")
    return cache


def subjects(facts: list[dict]) -> list[str]:
    return sorted({f["subject"] for f in facts})


def frame_path(model: str, layer: int, root: str = "runs") -> Path:
    return cache_path(model, root).parent / f"frames-L{layer}.pt"


def frame_keys(lm: LM, names: list[str], layer: int, bs: int = 96) -> dict:
    """Key at `layer` at the end of each name, read in each frame: {frame: tensor [len(names), d]}."""
    out = {}
    for fr in FRAMES:
        texts = [fr + n for n in names]
        out[fr] = lm.keys(texts, [lm.subject_end(t) for t in texts], [layer], bs=bs)[layer]
    return out


def build_frame_cache(model: str, layer: int, seed: int = 0, bs: int = 96) -> dict:
    facts, _, _ = fact_prompts(seed)
    names = subjects(facts)
    lm = LM(model)
    keys = frame_keys(lm, names, layer, bs)
    cache = {"model": model, "layer": layer, "subjects": names, "keys": {fr: k.half() for fr, k in keys.items()}}
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def load_frames(model: str, layer: int, names: list[str]) -> dict:
    """The donor's frame keys at `layer` for `names` (in that order); builds and saves the cache if missing."""
    path = frame_path(model, layer)
    if path.exists():
        cache = torch.load(path)
    else:
        cache = build_frame_cache(model, layer)
        torch.save(cache, path)
    if cache["subjects"] != names or set(cache["keys"]) != set(FRAMES):
        raise ValueError(f"{path} was built for other subjects or frames; delete it to rebuild")
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--root", default="runs", help="folder the cache goes under")
    ap.add_argument("--frames-layer", type=int, default=0, help="build the frame cache at this layer instead")
    args = ap.parse_args()
    if args.frames_layer:
        path = frame_path(args.model, args.frames_layer, args.root)
        cache = build_frame_cache(args.model, args.frames_layer, args.seed, args.bs)
    else:
        path = cache_path(args.model, args.root)
        cache = build_cache(args.model, args.seed, args.bs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
