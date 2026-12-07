"""The EOS repairs (competition/TRANSFER_THEORY.md sections 22, 25, 27 and 28): an arm's own recipe with the cross-entropy
of the appended terminal EOS weighted by the arm's terminal_weight (0, removed, unless the arm sets one) on the rows of
the config's target kinds, every input, row, draw, other weight and the original denominator kept. Research code:
subclasses the arm's trainer from outside halo/ and runs Halo's teacher_distill script with it.

  PK_EOS_CONFIG  configs/eos-repair.yaml, eos-all.yaml, eos-weight.yaml or names.yaml: the target kinds, the arms, the
                 replay file's kind counts and, where an arm repeats an earlier run, that run's first logged values
  PK_EOS_ARM     one of the config's arms; a natural or logit arm also reads pk.kdside's PK_KD_* variables

  PK_EOS_CONFIG=... PK_EOS_ARM=f python -m pk.eosrepair configs/key-f-eos.yaml --output_dir=...
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml

from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.trainers.distillation.divergences import pooled_token_mean, shifted_token_cross_entropy
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from pk.eosmask import IGNORE_INDEX, removed_term, row_key, terminal_targets
from pk.kdside import SCRIPT, KeyLogitTrainer
from pk.shortpass import SavedLogitMixin, ShortKeyMixin

UNBOUNDED_LENGTH = 1_000_000
FACT_KIND = "sentence"  # the fact rows, each built from Wikidata facts

# Filled by _with_row_kinds while the script prepares its split, before the trainer is built.
row_kinds: dict[bytes, str] = {}
split_kinds: dict[str, dict[str, int]] = {}


def _config() -> tuple[dict, str, dict]:
    cfg = yaml.safe_load(Path(os.environ["PK_EOS_CONFIG"]).read_text(encoding="utf-8"))
    arm = os.environ["PK_EOS_ARM"]
    if arm not in cfg["arms"]:
        raise ValueError(f"PK_EOS_ARM must be one of {sorted(cfg['arms'])}, got {arm!r}")
    return cfg, arm, cfg["arms"][arm]


def _provenance_kind(row: dict) -> str:
    """The row's kind; a fact row must also carry the fact ids and the Wikidata source the fact rows were built with."""
    kind = row["kind"]
    if kind == FACT_KIND and not (row["fact_ids"] and str(row["source"]).startswith("Wikidata")):
        raise RuntimeError(f"a {FACT_KIND} row lacks its fact ids or Wikidata source: {row['messages']!r}")
    return kind


def _with_row_kinds(prepare):
    """prepare_chat_text_split, then each processed training row's kind: the raw split's rows run through the same row
    processor, less those over max_length the split drops, must give the processed rows in order and token for token,
    so the provenance map keys exactly the tokens trained on, and no provenance column may survive into the processed
    rows."""
    cfg, _, _ = _config()

    def prepare_with_kinds(ds, tokenizer, args, training_config, model_config, generation_config, *, desc):
        train, test = prepare(ds, tokenizer, args, training_config, model_config, generation_config, desc=desc)
        leaked = set(train.column_names) & {"kind", "fact_ids", "templates", "source"}
        if leaked:
            raise RuntimeError(f"provenance columns {sorted(leaked)} reached the processed rows")
        raw, limit = ds["train"], training_config.max_length
        # Untruncated, so a row over the limit keeps its length here and is dropped by the split's own rule.
        process = build_chat_row_processor(
            tokenizer=tokenizer, max_length=UNBOUNDED_LENGTH,
            eos_token_ids=resolve_eos_token_ids(tokenizer, model_config, generation_config),
            **text_render_kwargs(args))
        held, kept, dropped = iter(train["input_ids"]), 0, Counter()
        for row in raw:
            ids, kind = list(process(row)["input_ids"]), _provenance_kind(row)
            if len(ids) > limit:
                dropped[kind] += 1
                continue
            if list(next(held, [])) != ids:
                raise RuntimeError(f"processed training row {kept} does not match its raw row reprocessed")
            kept += 1
            if row_kinds.setdefault(row_key(ids), kind) != kind:
                raise RuntimeError(f"processed training row {kept - 1}'s tokens belong to rows of two kinds")
        if kept != len(train):
            raise RuntimeError(f"{kept} raw rows within max_length against {len(train)} processed training rows")
        split_kinds["train"] = dict(Counter(raw["kind"]))
        split_kinds["train_dropped_over_max_length"] = dict(dropped)
        split_kinds["test"] = dict(Counter(ds["test"]["kind"]))
        total = Counter(raw["kind"]) + Counter(ds["test"]["kind"])
        if dict(total) != cfg["replay"]["kinds"]:
            raise RuntimeError(f"the replay file's kinds are {dict(total)}, not {cfg['replay']['kinds']}")
        print(f"eos-repair: provenance map over {len(train)} training rows, kinds {split_kinds}", flush=True)
        return train, test

    return prepare_with_kinds


class EosRepairMixin:
    """compute_loss minus (1 - terminal_weight) of the targeted EOS cross-entropy over the original supervised count;
    training only, so eval loss stays the original objective's. The logged eos_removed_ce is that cross-entropy whole.
    The first micro-batch and the first log are checked before training goes on, against the original run's values
    where the config records them."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eos_cfg, self._eos_arm, self._eos_spec = _config()
        self._eos_weight = float(self._eos_spec.get("terminal_weight", 0.0))
        if not 0.0 <= self._eos_weight <= 1.0:
            raise ValueError(f"terminal_weight must be in [0, 1], got {self._eos_weight}")
        tokenizer = resolve_tokenizer(self.processing_class)
        self._eos_id = self._eos_cfg["eos_token_id"]
        if tokenizer.eos_token_id != self._eos_id:
            raise RuntimeError(f"the tokenizer's EOS is {tokenizer.eos_token_id}, not {self._eos_id}")
        if not row_kinds:
            raise RuntimeError("the provenance map is empty: run through pk.eosrepair's main")
        self._eos_totals = {"micro_batches": 0, "rows": Counter(), "targets": 0, "kept_eos_rows": 0,
                            "supervised_tokens": 0, "removed_ce_sum": 0.0, "first_step": None, "first_log": None,
                            "resumed_at_step": None}
        self._eos_started = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self.model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
        labels = inputs["labels"]
        cut = terminal_targets(inputs["input_ids"].detach().cpu(), inputs["attention_mask"].detach().cpu(),
                               labels.detach().cpu(), row_kinds, self._eos_cfg["target_kinds"], self._eos_id)
        removed, per_target = removed_term(outputs.logits[..., : self._vocab_width], labels, cut["rows"],
                                           cut["positions"], shifted_token_cross_entropy)
        supervised = int((labels[..., 1:] != IGNORE_INDEX).sum())
        if not self._eos_started:
            self._eos_started = True
            if self.state.global_step == 0:
                self._check_first_batch(loss, removed, per_target, outputs.logits, labels, cut, supervised)
            else:
                self._eos_totals["resumed_at_step"] = self.state.global_step
        loss = loss - (1.0 - self._eos_weight) * removed
        self.store_batch_metrics({"eos_removed_ce": removed.detach(),
                                  "eos_target_share": len(cut["rows"]) / max(supervised, 1)}, "train", 1)
        totals = self._eos_totals
        totals["micro_batches"] += 1
        totals["rows"].update(cut["kinds"])
        totals["targets"] += len(cut["rows"])
        totals["kept_eos_rows"] += cut["kept"]
        totals["supervised_tokens"] += supervised
        totals["removed_ce_sum"] += float(per_target.detach().sum())
        return (loss, outputs) if return_outputs else loss

    def _check_first_batch(self, loss, removed, per_target, logits, labels, cut, supervised):
        """The first batch, recomputed: its supervised count and cross-entropy as the original run logged them, each
        removed term equal to the full cross-entropy at its position, and the cut equal to the direct
        repaired mean over the original count."""
        first = self._eos_cfg.get("first_step")
        hard = labels[..., 1:]
        mask = hard != IGNORE_INDEX
        with torch.no_grad():
            full = shifted_token_cross_entropy(logits[..., :-1, : self._vocab_width].detach(), hard)
            sft = float(pooled_token_mean(full, mask))
            rows = torch.tensor(cut["rows"], device=full.device)
            prev = torch.tensor(cut["positions"], device=full.device) - 1
            at_targets = full[rows, prev]
            direct = float(((full * mask).sum() - at_targets.sum()) / mask.sum())
        label_tokens = int((labels != IGNORE_INDEX).sum())
        record = {"supervised_tokens": supervised, "label_tokens": label_tokens, "targets": len(cut["rows"]),
                  "kinds": dict(Counter(cut["kinds"])),
                  "sft_loss": sft, "removed": float(removed), "repaired_sft": direct, "loss": float(loss)}
        self._eos_totals["first_step"] = record
        print(f"eos-repair first batch: {json.dumps(record)}", flush=True)
        failures = []
        if first and label_tokens != first["label_tokens"]:
            failures.append(f"label tokens {label_tokens}, the original's {first['label_tokens']}")
        if supervised != label_tokens - labels.size(0):
            failures.append(f"{supervised} shifted targets against {label_tokens} labels in {labels.size(0)} rows")
        if first and abs(sft - first["sft_loss"]) > first["sft_tolerance"] * first["sft_loss"]:
            failures.append(f"cross-entropy {sft!r}, the original's {first['sft_loss']!r}")
        if not cut["rows"]:
            failures.append("no row of a target kind in the first batch")
        if not torch.allclose(at_targets.float(), per_target.detach(), rtol=1e-5, atol=1e-6):
            failures.append("the removed terms differ from the full cross-entropy at their positions")
        if abs((sft - float(removed)) - direct) > 1e-5 * sft:
            failures.append(f"cross-entropy minus the removed term {sft - float(removed)!r} against {direct!r}")
        if not math.isfinite(float(loss)):
            failures.append(f"loss {float(loss)!r}")
        if failures:
            raise RuntimeError("eos-repair first-batch check failed: " + "; ".join(failures))

    def log(self, logs, start_time=None):
        super().log(logs, start_time)
        if "loss" not in logs or not self._eos_started:
            return
        if self._eos_totals["first_step"] is not None and self._eos_totals["first_log"] is None:
            self._check_first_log(self.state.log_history[-1])
        self._write_totals()

    def _check_first_log(self, entry: dict) -> None:
        """The side term the arm names, at the original's step-1 value where recorded, and a finite gradient norm."""
        spec, name = self._eos_spec, self._eos_spec.get("side")
        side = entry.get(name)
        keys = ("step", "loss", "sft_loss", *([name] if name else []), "grad_norm", "eos_removed_ce")
        self._eos_totals["first_log"] = {k: entry.get(k) for k in keys}
        failures = []
        if entry.get("step") != 1:
            failures.append(f"the first log is step {entry.get('step')}, not 1")
        if name and (side is None or not math.isfinite(side)):
            failures.append(f"{name} {side!r} in the first log")
        elif name and "first_side" in spec:
            tolerance = self._eos_cfg["first_step"]["side_tolerance"]
            if abs(side - spec["first_side"]) > tolerance * abs(spec["first_side"]) + 1e-6:
                failures.append(f"{name} {side!r}, the original's {spec['first_side']!r}")
        if not math.isfinite(entry.get("grad_norm", float("nan"))):
            failures.append(f"grad_norm {entry.get('grad_norm')!r}")
        print(f"eos-repair first log: {json.dumps(self._eos_totals['first_log'])}", flush=True)
        if failures:
            raise RuntimeError("eos-repair first-log check failed: " + "; ".join(failures))

    def _write_totals(self) -> None:
        totals = {**self._eos_totals, "rows": dict(self._eos_totals["rows"]), "arm": self._eos_arm,
                  "terminal_weight": self._eos_weight, "global_step": self.state.global_step,
                  "split_kinds": split_kinds}
        path = Path(self.args.output_dir, "eos-repair.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(totals, indent=1), encoding="utf-8")


class EosRepairTrainer(EosRepairMixin, DistributedTeacherDistillationTrainer):
    pass


class EosRepairKeyLogitTrainer(EosRepairMixin, KeyLogitTrainer):
    pass


class ShortEosRepairTrainer(EosRepairMixin, ShortKeyMixin, DistributedTeacherDistillationTrainer):
    pass


class ShortEosRepairKeyLogitTrainer(EosRepairMixin, SavedLogitMixin, KeyLogitTrainer):
    pass


# (a logit arm, an arm marked `short` in its config) -> the trainer
TRAINERS = {
    (False, False): EosRepairTrainer,
    (True, False): EosRepairKeyLogitTrainer,
    (False, True): ShortEosRepairTrainer,
    (True, True): ShortEosRepairKeyLogitTrainer,
}


def main():
    _, _, spec = _config()
    logit_arm = bool(spec.get("natural_arm") or spec.get("kd"))
    if logit_arm != bool(os.environ.get("PK_KD_ROWS")):
        raise ValueError("a logit arm reads its side term from PK_KD_*, and any other arm from its training config")
    spec_ = importlib.util.spec_from_file_location("teacher_distill", SCRIPT)
    script = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(script)
    script.prepare_chat_text_split = _with_row_kinds(script.prepare_chat_text_split)
    script.DistributedTeacherDistillationTrainer = TRAINERS[logit_arm, bool(spec.get("short"))]
    sys.argv = [str(SCRIPT), *sys.argv[1:]]
    script.with_distributed_teardown(script.main)()


if __name__ == "__main__":
    main()
