"""Logit baselines for the key term: the same drawn rows, schedule and weight, with a term against the live teacher's
next-token logits in place of the mapped state. Research code: it subclasses Halo's distillation trainer from outside
halo/ and runs Halo's own teacher_distill script with that class.

  PK_KD_ROWS     a {"text": ...} jsonl, the rows drawn as the key term draws its rows (seed, step, draw)
  PK_KD_POSITION last  the row's last position, the one the key term supervises (the next token after it)
                 all   every position of the row
  PK_KD_LOSS     kl            forward KL(teacher || student) at PK_KD_TEMPERATURE, every logit row
                 kl_support    the same KL over the tokenizer's ids, centered_mse's support
                 centered_mse  pk.sideloss.side_centered_mse over the tokenizer's ids
  PK_KD_TEMPERATURE  tau for the KL losses, as tau^2 KL at tau (pk.sideloss.side_kl); 1 when unset, and centered_mse
                 refuses any other value
  PK_KD_WEIGHT   the term's weight beside the replay cross-entropy (the key term's key_alignment_weight)
  PK_KD_BATCH    rows a step (key_alignment_batch_size)
  PK_KD_TEACHER_ROWS  optional, a {"text": ...} jsonl beside PK_KD_ROWS, row for row: the teacher reads row r of this
                 file where the student reads row r of PK_KD_ROWS, each at its own last position (PK_KD_POSITION
                 last only); the shuffled-teacher control
  PK_KD_ANCHOR   optional, pk.anchor's anchor.pt: the target becomes pk.sideloss.anchored_target, the teacher's
                 centered last-position logits less their frozen frame mean plus the initial student's (centered_mse
                 and PK_KD_POSITION last only)
  PK_KD_ANCHOR_STEP0  the anchored term pk.anchor computed on step 0's draw at the base student; a run that starts
                 at step 0 raises unless its first draw lands within ANCHOR_TOLERANCE of it

  PK_KD_ROWS=/mnt/halo/twoteach/align-rows.jsonl PK_KD_POSITION=last PK_KD_LOSS=kl PK_KD_WEIGHT=4 PK_KD_BATCH=32 \\
      python -m pk.kdside platos_key/configs/tt-student-kd.yaml --teacher_model=... --max_steps=3750
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

from halo.model_loading.parallel.peft_setup import peft_bf16_autocast
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.trainers.distillation.key_alignment import append_alignment_rows, draw_key_alignment_rows
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from pk.sideloss import (
    LOSSES,
    POSITIONS,
    anchored_target,
    centered,
    last_rows,
    position_mask,
    side_centered_mse,
    side_kl,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "training" / "distillation" / "teacher_distill.py"
ANCHOR_TOLERANCE = 0.02  # relative, the first draw's anchored term against pk.anchor's step-0 value


def _token_rows(tokenizer, path: str) -> list[torch.Tensor]:
    texts = [json.loads(x)["text"] for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [torch.tensor(tokenizer(t)["input_ids"], dtype=torch.long) for t in texts]


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class KeyLogitTrainer(DistributedTeacherDistillationTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.teacher_model is None:
            raise ValueError("pk.kdside reads the live teacher: run with a teacher_model and distill_alpha 0.")
        if self.args.key_alignment_weight:
            raise ValueError("pk.kdside replaces the key term: set key_alignment_weight 0.")
        self._kd_position = os.environ["PK_KD_POSITION"]
        if self._kd_position not in POSITIONS:
            raise ValueError(f"PK_KD_POSITION must be one of {POSITIONS}, got {self._kd_position!r}")
        self._kd_loss = os.environ["PK_KD_LOSS"]
        if self._kd_loss not in LOSSES:
            raise ValueError(f"PK_KD_LOSS must be one of {LOSSES}, got {self._kd_loss!r}")
        self._kd_temperature = float(os.environ.get("PK_KD_TEMPERATURE", "1"))
        if not self._kd_temperature > 0:
            raise ValueError(f"PK_KD_TEMPERATURE must be positive, got {self._kd_temperature}")
        if self._kd_loss == "centered_mse" and self._kd_temperature != 1:
            raise ValueError("centered_mse is KL's infinite-temperature limit and takes no PK_KD_TEMPERATURE.")
        self._kd_weight = float(os.environ["PK_KD_WEIGHT"])
        self._kd_batch = int(os.environ["PK_KD_BATCH"])
        tokenizer = resolve_tokenizer(self.processing_class)
        self._kd_support = len(tokenizer)
        rows = min(m.config.get_text_config().vocab_size for m in (self.model, self.teacher_model))
        if self._kd_support > rows:
            raise ValueError(f"the tokenizer's {self._kd_support} ids exceed the {rows} logit rows both models hold")
        self._kd_rows = _token_rows(tokenizer, os.environ["PK_KD_ROWS"])
        self._kd_teacher_rows = None
        if os.environ.get("PK_KD_TEACHER_ROWS"):
            self._kd_teacher_rows = _token_rows(tokenizer, os.environ["PK_KD_TEACHER_ROWS"])
            if len(self._kd_teacher_rows) != len(self._kd_rows):
                raise ValueError(f"PK_KD_TEACHER_ROWS holds {len(self._kd_teacher_rows)} rows and PK_KD_ROWS "
                                 f"{len(self._kd_rows)}; give the teacher one row for each student row.")
            if self._kd_position != "last":
                raise ValueError("PK_KD_TEACHER_ROWS pairs each row's last position with its partner's: set "
                                 "PK_KD_POSITION=last.")
        self._kd_anchor = None
        if os.environ.get("PK_KD_ANCHOR"):
            self._kd_anchor = self._load_anchor(os.environ["PK_KD_ANCHOR"], float(os.environ["PK_KD_ANCHOR_STEP0"]))
        self._kd_step, self._kd_draw = -1, 0

    def _load_anchor(self, path: str, step0: float) -> dict:
        """pk.anchor's frozen frame means, after checking they were built on these rows and partner rows."""
        if self._kd_loss != "centered_mse" or self._kd_position != "last":
            raise ValueError("PK_KD_ANCHOR anchors the centered_mse target at each row's last position: set "
                             "PK_KD_LOSS=centered_mse and PK_KD_POSITION=last.")
        anchor = torch.load(path, weights_only=True)
        checks = {"support": anchor["support"] == self._kd_support,
                  "rows_sha256": anchor["rows_sha256"] == _sha256(os.environ["PK_KD_ROWS"]),
                  "row_count": len(anchor["frame_of_row"]) == len(self._kd_rows)}
        if self._kd_teacher_rows is not None:
            checks["partners_sha256"] = anchor["partners_sha256"] == _sha256(os.environ["PK_KD_TEACHER_ROWS"])
        failed = [k for k, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"PK_KD_ANCHOR was not built on these rows ({', '.join(failed)} differ): rerun "
                             f"pk.anchor means on PK_KD_ROWS and PK_KD_TEACHER_ROWS.")
        return {"frames": anchor["frame_of_row"], "mu_teacher": anchor["mu_teacher"], "mu_base": anchor["mu_base"],
                "step0": step0, "checked": False}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if not self.model.training:
            return result
        loss, outputs = result if return_outputs else (result, None)
        kd = self._kd_term(model)
        self.store_batch_metrics({"kd_side_loss": kd.detach()}, "train", 1)
        loss = loss + self._kd_weight * kd
        return (loss, outputs) if return_outputs else loss

    def _kd_term(self, model) -> torch.Tensor:
        step = self.state.global_step
        self._kd_draw = self._kd_draw + 1 if step == self._kd_step else 0
        self._kd_step = step
        drawn = draw_key_alignment_rows(len(self._kd_rows), self._kd_batch, seed=self.args.seed, step=step,
                                        draw=self._kd_draw)
        device = self.accelerator.device
        empty = torch.zeros((0, 0), dtype=torch.long)
        input_ids, attention_mask, last = append_alignment_rows(empty, empty, [self._kd_rows[r] for r in drawn])
        input_ids, attention_mask, last = input_ids.to(device), attention_mask.to(device), last.to(device)
        mask = position_mask(attention_mask, last, self._kd_position)
        width = self._vocab_width
        teacher_ids, teacher_mask = input_ids, attention_mask
        if self._kd_teacher_rows is not None:
            teacher_ids, teacher_mask, teacher_last = (
                t.to(device) for t in append_alignment_rows(empty, empty, [self._kd_teacher_rows[r] for r in drawn]))
        with torch.no_grad():
            teacher_logits = self.teacher_model(input_ids=teacher_ids, attention_mask=teacher_mask,
                                                use_cache=False).logits[..., :width]
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, device):
            student_logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        if self._kd_anchor is not None:
            teacher_last = teacher_last if self._kd_teacher_rows is not None else last
            return self._anchored_term(torch.as_tensor(drawn), student_logits, last, input_ids, teacher_logits,
                                       teacher_last, teacher_ids)
        if self._kd_teacher_rows is not None:
            teacher_logits, _ = last_rows(teacher_logits, teacher_last)
            student_logits, mask = last_rows(student_logits, last)
        if self._kd_loss == "centered_mse":
            return side_centered_mse(student_logits, teacher_logits, mask, self._kd_support)
        if self._kd_loss == "kl_support":
            return side_kl(student_logits, teacher_logits, mask, self._kd_support, self._kd_temperature)
        return side_kl(student_logits[..., :width], teacher_logits, mask, temperature=self._kd_temperature)

    def _anchored_term(self, drawn, student_logits, last, input_ids, teacher_logits, teacher_last, teacher_ids):
        anchor, support = self._kd_anchor, self._kd_support
        if not anchor["checked"]:
            for k in ("frames", "mu_teacher", "mu_base"):
                anchor[k] = anchor[k].to(student_logits.device)
        frames = anchor["frames"][drawn.to(student_logits.device)]
        student, mask = last_rows(student_logits, last)
        teacher, _ = last_rows(teacher_logits, teacher_last)
        target = anchored_target(teacher, frames, anchor["mu_teacher"], anchor["mu_base"], support)
        term = side_centered_mse(student, target, mask, support)
        if not anchor["checked"]:
            self._check_anchor_draw(term, target, centered(teacher, support), frames, drawn, input_ids, last,
                                    teacher_ids, teacher_last)
        return term

    def _check_anchor_draw(self, term, target, teacher, frames, drawn, input_ids, last, teacher_ids,
                           teacher_last) -> None:
        """The first draw's embedded checks: a finite target, teacher differences within a frame kept, every student
        and teacher row read at its own final token (the comma, merged into one token after a final '.', ')', '!' or
        '?'), the weight in use, and on a run that starts at step 0 the value pk.anchor computed."""
        anchor = self._kd_anchor
        i, j = torch.nonzero(torch.triu(frames[:, None] == frames[None, :], 1), as_tuple=True)
        drift = ((target[i] - target[j]) - (teacher[i] - teacher[j])).abs().max().item() if len(i) else 0.0
        rows = torch.arange(len(last), device=last.device)
        teacher_rows = self._kd_teacher_rows if self._kd_teacher_rows is not None else self._kd_rows
        own_end = {"student": [self._kd_rows[r][-1].item() for r in drawn.tolist()],
                   "teacher": [teacher_rows[r][-1].item() for r in drawn.tolist()]}
        read = {"student": input_ids[rows, last].tolist(), "teacher": teacher_ids[rows, teacher_last].tolist()}
        ends = {side: sorted(set(read[side])) for side in read}
        value, from_start = term.item(), self.state.global_step == 0 and self._kd_draw == 0
        rel = abs(value - anchor["step0"]) / anchor["step0"]
        record = {"anchor_first_draw": value, "step": self.state.global_step, "predicted_step0": anchor["step0"],
                  "rel_diff": rel if from_start else None, "within_frame_pairs": len(i), "within_frame_drift": drift,
                  "finite": bool(torch.isfinite(target).all()), "last_tokens": ends,
                  "own_final_token": read == own_end, "weight": self._kd_weight,
                  "frames": torch.bincount(frames, minlength=len(anchor["mu_teacher"])).tolist()}
        print(json.dumps(record), flush=True)
        if (not record["finite"] or drift > 1e-3 or not record["own_final_token"]
                or (from_start and rel > ANCHOR_TOLERANCE)):
            raise RuntimeError(f"the anchored term's first draw fails its checks: {record}")
        anchor["checked"] = True


def main():
    spec = importlib.util.spec_from_file_location("teacher_distill", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.DistributedTeacherDistillationTrainer = KeyLogitTrainer
    sys.argv = [str(SCRIPT), *sys.argv[1:]]
    script.with_distributed_teardown(script.main)()


if __name__ == "__main__":
    main()
