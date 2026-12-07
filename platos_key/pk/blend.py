"""Blends a fine-tuned checkpoint with the model it was trained from: base + share * (tuned - base), weight by weight.

python -m pk.blend CHECKPOINT OUT --share 0.75 [--base Qwen/Qwen3-1.7B-Base]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def blend(base: dict[str, torch.Tensor], tuned: dict[str, torch.Tensor], share: float) -> dict[str, torch.Tensor]:
    """Computed in fp32 and returned in the tuned weights' dtype. Raises when the two hold different weights."""
    if base.keys() != tuned.keys():
        raise ValueError(f"only one of the two models holds {sorted(base.keys() ^ tuned.keys())}")
    return {k: torch.lerp(base[k].float(), t.float(), share).to(t.dtype) for k, t in tuned.items()}


def _load_weights(folder: Path) -> dict[str, torch.Tensor]:
    return {k: t for f in sorted(folder.glob("*.safetensors")) for k, t in load_file(f).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--share", type=float, required=True, help="the tuned model's share: 0 is the base, 1 the checkpoint"
    )
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B-Base", help="the Hub ID the checkpoint was trained from")
    args = ap.parse_args()
    base = Path(snapshot_download(args.base, allow_patterns=["*.safetensors"]))
    blended = blend(_load_weights(base), _load_weights(args.checkpoint), args.share)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in (
        p for p in args.checkpoint.iterdir() if p.suffix in {".json", ".jinja"} and p.name != "trainer_state.json"
    ):
        shutil.copyfile(path, args.out / path.name)
    save_file(blended, args.out / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    main()
