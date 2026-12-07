"""The named-entity side terms with their spare work left out, same loss and gradients: the key term's student pass ends
at the block its loss reads, and the centered-logit term reads the 8B's last-position states saved once at the start,
through the 8B's own head. Each checks its first value against the long way. One process, no FSDP."""

from __future__ import annotations

import json
import time

import torch

from halo.trainers.distillation.key_alignment import (
    append_alignment_rows,
    draw_key_alignment_rows,
    key_alignment_loss,
    last_token_states,
)
from pk.sideloss import side_centered_mse

TOLERANCE = 0.01  # relative, a short pass's first value against the long one's: bf16 kernels differ by batch shape
ROWS_PER_FORWARD = 128


def padded(rows: list[torch.Tensor], device) -> tuple[torch.Tensor, ...]:
    """Right-padded ids, their mask and each row's last position."""
    empty = torch.zeros((0, 0), dtype=torch.long)
    return tuple(t.to(device) for t in append_alignment_rows(empty, empty, rows))


def block_states(model, rows: list[torch.Tensor], layer: int, device) -> torch.Tensor:
    """last_token_states' values, running no block above `layer`: the input of the final norm after that many blocks."""
    input_ids, mask, last = padded(rows, device)
    base, seen = model.model, []
    handle = base.norm.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    depth, base.config.num_hidden_layers = base.config.num_hidden_layers, layer
    try:
        base(input_ids=input_ids, attention_mask=mask, use_cache=False)
    finally:
        base.config.num_hidden_layers = depth
        handle.remove()
    return seen[0][torch.arange(len(rows), device=device), last]


def last_logits(model, rows: list[torch.Tensor], device) -> torch.Tensor:
    """Each row's next-token logits at its last position, the only ones projected."""
    input_ids, mask, last = padded(rows, device)
    hidden = model.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(rows), device=device), last])


def verify_short(name: str, short: torch.Tensor, long: torch.Tensor) -> None:
    gap = ((short - long).float().norm() / long.float().norm()).item()
    print(json.dumps({"short_pass": name, "relative_gap": gap}), flush=True)
    if not gap <= TOLERANCE:
        raise RuntimeError(f"{name}'s short pass differs from the long one by {gap:.4f} of its norm")


class ShortKeyMixin:
    """The key term on a student pass that stops at the map's student block."""

    _short_checked = False

    def _key_alignment_term(self, model) -> torch.Tensor:
        alignment, device = self._key_alignment, self.accelerator.device
        drawn = self._draw_key_alignment_rows()
        rows = [alignment.student_rows[row] for row in drawn]
        states = block_states(model, rows, alignment.student_layer, device)
        if not self._short_checked:
            self._short_checked = True
            with torch.no_grad():
                verify_short("key states", states, last_token_states(model, rows, alignment.student_layer, device))
        return key_alignment_loss(states, alignment.targets[drawn].to(device), alignment.spread)


class SavedLogitMixin:
    """pk.kdside's centered-logit term at each row's last position, against states the 8B gives once before training.
    The 8B's blocks are freed after that and only its head stays on the GPU."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self._kd_loss, self._kd_position) != ("centered_mse", "last") or self._kd_teacher_rows or self._kd_anchor:
            raise ValueError("saved teacher states serve the plain centered_mse term at the last position only")
        start, device, teacher = time.time(), self.accelerator.device, self.teacher_model
        saved = []
        with torch.no_grad():
            for i in range(0, len(self._kd_rows), ROWS_PER_FORWARD):
                rows = self._kd_rows[i : i + ROWS_PER_FORWARD]
                input_ids, mask, last = padded(rows, device)
                hidden = teacher.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
                saved.append(hidden[torch.arange(len(rows), device=device), last])
            self._kd_saved, self._kd_head = torch.cat(saved), teacher.lm_head
            drawn = draw_key_alignment_rows(len(self._kd_rows), self._kd_batch, seed=self.args.seed, step=0, draw=0)
            long = super()._kd_term(self.model)
            self._kd_step, self._kd_draw = -1, 0  # the check drew step 0's rows, which training draws again
            verify_short("centered_mse", self._saved_term(self.model, drawn), long)
        teacher.model = None
        torch.cuda.empty_cache()
        print(json.dumps({"saved_teacher_states": list(self._kd_saved.shape), "seconds": time.time() - start}), flush=True)

    def _saved_term(self, model, drawn) -> torch.Tensor:
        student = last_logits(model, [self._kd_rows[row] for row in drawn], self.accelerator.device)[:, None]
        with torch.no_grad():
            teacher = self._kd_head(self._kd_saved[drawn.to(self._kd_saved.device)])[:, None]
        mask = torch.ones(student.shape[:2], dtype=torch.bool, device=student.device)
        return side_centered_mse(student, teacher, mask, self._kd_support)

    def _kd_term(self, model) -> torch.Tensor:
        step = self.state.global_step
        self._kd_draw = self._kd_draw + 1 if step == self._kd_step else 0
        self._kd_step = step
        return self._saved_term(model, draw_key_alignment_rows(len(self._kd_rows), self._kd_batch,
                                                               seed=self.args.seed, step=step, draw=self._kd_draw))
