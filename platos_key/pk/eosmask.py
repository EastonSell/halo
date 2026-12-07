"""The terminal-EOS cut of the EOS repairs (competition/TRANSFER_THEORY.md sections 22 and 25), in plain torch so it is
tested without Halo: which positions a micro-batch's rows of the target kinds end on, and the cross-entropy those
targets add over the micro-batch's original supervised count."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping

import numpy as np
import torch

IGNORE_INDEX = -100


def row_key(ids) -> bytes:
    """A row's token ids as bytes: the key from a micro-batch row's attended tokens to its provenance kind."""
    return np.asarray(ids, dtype=np.int64).tobytes()


def terminal_targets(input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor,
                     kinds: Mapping[bytes, str], target_kinds: Collection[str], eos_id: int) -> dict:
    """One micro-batch's cut, from CPU tensors ``[B, L]`` with unshifted labels: ``rows`` and ``positions`` (each row
    of a target kind and the index of its last attended token, an EOS input whose label is EOS), each row's ``kind``,
    and ``kept``, the other rows whose last attended label is EOS. Padding is read from the attention mask alone, never
    from the EOS id, since pad and EOS share it. Raises on a row the provenance map lacks, a mask that is not one
    contiguous span, a label outside the attended span, or a target row that does not end on a supervised EOS."""
    attended = attention_mask.bool()
    outside = (labels != IGNORE_INDEX) & ~attended
    if outside.any():
        rows = sorted({int(r) for r in outside.nonzero()[:, 0]})
        raise RuntimeError(f"rows {rows} carry labels outside their attention mask: the collator's labels and mask "
                           "disagree, so the supervised count would include padding.")
    rows, positions, row_kinds, kept = [], [], [], 0
    for r in range(input_ids.size(0)):
        span = attended[r].nonzero().flatten()
        if span.numel() == 0:
            raise RuntimeError(f"row {r} has no attended token")
        first, last = int(span[0]), int(span[-1])
        if last - first + 1 != span.numel():
            raise RuntimeError(f"row {r}'s attention mask is not one contiguous span")
        kind = kinds.get(row_key(input_ids[r, first:last + 1]))
        if kind is None:
            raise RuntimeError(f"row {r}'s tokens match no training row in the provenance map: the batch is not the "
                               "training split the map was built from.")
        row_kinds.append(kind)
        ends_on_eos = int(input_ids[r, last]) == eos_id and int(labels[r, last]) == eos_id
        if kind not in target_kinds:
            kept += ends_on_eos
            continue
        if not ends_on_eos:
            raise RuntimeError(f"row {r} is a {kind} row whose last attended token is not a supervised EOS "
                               f"(input {int(input_ids[r, last])}, label {int(labels[r, last])}, EOS {eos_id}).")
        if last == 0:
            raise RuntimeError(f"row {r} is a lone EOS: no position predicts it")
        rows.append(r)
        positions.append(last)
    return {"rows": rows, "positions": positions, "kinds": row_kinds, "kept": kept}


def removed_term(logits: torch.Tensor, labels: torch.Tensor, rows: list[int], positions: list[int],
                 token_cross_entropy: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> tuple[torch.Tensor,
                                                                                                    torch.Tensor]:
    """``(removed, per_target)``: the targeted EOS cross-entropies over the micro-batch's original supervised count,
    and each target's own cross-entropy. ``logits`` are the model's unshifted ``[B, L, V]``; the logit at position
    ``p - 1`` predicts the EOS at ``p``. ``token_cross_entropy`` takes shifted ``[B, S, V]`` logits and ``[B, S]``
    labels and returns un-reduced ``[B, S]``, the function the loss itself uses. Subtracted from the loss, ``removed``
    takes those targets out and leaves every other term's coefficient as it was: an ignore-index mean would divide the
    remaining terms by fewer tokens and scale them up against the side term."""
    shifted = labels[..., 1:]
    count = (shifted != IGNORE_INDEX).sum(dtype=torch.float32).clamp(min=1.0)
    if not rows:
        return logits.new_zeros((), dtype=torch.float32), logits.new_zeros((0,), dtype=torch.float32)
    device = logits.device
    rows_t = torch.tensor(rows, device=device)
    prev = torch.tensor(positions, device=device) - 1
    targets = labels[rows_t, prev + 1]
    per_target = token_cross_entropy(logits[rows_t, prev][None], targets[None])[0].float()
    return per_target.sum() / count, per_target
