"""Training time and peak GPU memory of the submission's recipe under each way of learning from the 8B, on one GPU.

  facts      no teacher: the fact sentences, paragraphs and web rows alone
  key        as submitted: pull the hidden state at 32 names a step, the 8B's states read from a file
  key_short  the same loss with the student's pass stopped at the block it reads (pk.shortpass)
  logits     the 8B's logits after the same 32 names, squared error, from states saved once (pk.shortpass)
  kd         Halo's ordinary distillation on the training text, the 8B run on every batch
  kd_top32   the same on the 8B's top 32 tokens

A name ending in _chunked adds Halo's use_chunked_distillation_loss, which projects the logits in chunks. Every run is a
fresh process over the same first batches, in the order given and then back. The pk.keycache and pk.keymap work that the
key arms need first is timed apart.

  cd <dataset>/training && python -m pk.speed --arms facts,key,kd --out speed.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import yaml

from pk.kdside import SCRIPT, KeyLogitTrainer
from pk.shortpass import SavedLogitMixin, ShortKeyMixin

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "submission-train.yaml"
MARK = "pk.speed: "
# What each arm changes in the recipe, whose key_alignment_* fields only the key arms keep.
ARMS = {
    "facts": {},
    "key": {},
    "key_short": {},
    "logits": {},
    "kd": {"distill_alpha": 0.5},
    "kd_top32": {"distill_alpha": 0.5, "distill_topk": 32},
}
ARMS |= {f"{arm}_chunked": {**cfg, "use_chunked_distillation_loss": True} for arm, cfg in ARMS.items()}
# pk.kdside's settings for the logits arm: names.yaml's cmse, at the submission's 32 rows a step.
LOGITS_ENV = {"PK_KD_ROWS": "name-rows.jsonl", "PK_KD_POSITION": "last", "PK_KD_LOSS": "centered_mse",
              "PK_KD_WEIGHT": "0.3216", "PK_KD_BATCH": "32"}


def train(arm: str, config: str) -> None:
    spec = importlib.util.spec_from_file_location("teacher_distill", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    plain = script.DistributedTeacherDistillationTrainer
    bases = {"key_short": (ShortKeyMixin, plain), "logits": (SavedLogitMixin, KeyLogitTrainer)}.get(
        arm.removesuffix("_chunked"), (plain,))

    class TimedTrainer(*bases):
        def train(self, *args, **kwargs):
            torch.cuda.reset_peak_memory_stats()
            out = super().train(*args, **kwargs)
            print(MARK + json.dumps({"seconds": out.metrics["train_runtime"], "steps": self.state.global_step,
                                     "peak_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)
            return out

    script.DistributedTeacherDistillationTrainer = TimedTrainer
    sys.argv = [str(SCRIPT), config]
    script.with_distributed_teardown(script.main)()


def run(arm: str, steps: int, targets: Path, work: Path) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) | ARMS[arm]
    if arm.startswith("key"):
        cfg["key_alignment_targets"] = str(targets)
    else:
        cfg = {k: v for k, v in cfg.items() if not k.startswith("key_alignment")}
    out = work / arm
    cfg |= {"output_dir": str(out), "max_steps": steps, "save_strategy": "no", "eval_strategy": "no"}
    path = work / f"{arm}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = os.environ | (LOGITS_ENV if arm.startswith("logits") else {})
    proc = subprocess.Popen([sys.executable, "-m", "pk.speed", "--arm", arm, "--config", str(path)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith(MARK):
            found = json.loads(line[len(MARK):])
    shutil.rmtree(out, ignore_errors=True)
    code = proc.wait()
    return found or {"failed": code}


def timed(*args: str) -> float:
    start = time.time()
    subprocess.run([sys.executable, "-m", *args], check=True)
    return round(time.time() - start, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, help="train this one arm, with --config")
    ap.add_argument("--config")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--fit-map", action="store_true", help="also time pk.keymap")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.arm:
        return train(args.arm, args.config)
    work = Path(tempfile.mkdtemp())
    targets, arms = work / "targets.pt", args.arms.split(",")
    report = {"gpu": torch.cuda.get_device_name(), "steps": args.steps, "order": arms + arms[::-1], "runs": []}
    report["seconds_saving_states"] = timed("pk.keycache", "absolute", "--teacher", "Qwen/Qwen3-8B-Base", "--map",
                                            "map-pk.pt", "--rows", "name-rows.jsonl", "--out", str(targets))
    for arm in report["order"]:
        report["runs"].append({"arm": arm, **run(arm, args.steps, targets, work)})
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if args.fit_map:
        report["seconds_fitting_map"] = timed("pk.keymap", "--out", str(work / "key"))
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
