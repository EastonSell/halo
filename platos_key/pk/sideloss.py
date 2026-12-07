"""Side terms that supervise a student's next-token logits at chosen positions against a frozen teacher's: forward KL
at a temperature, and the centered-logit squared error that is its infinite-temperature limit. No Halo imports, so the
Halo trainer (pk.kdside) and the local analyses share one definition."""

from __future__ import annotations

import torch

POSITIONS = ("last", "all")
LOSSES = ("kl", "kl_support", "centered_mse")


def position_mask(attention_mask: torch.Tensor, last: torch.Tensor, position: str) -> torch.Tensor:
    if position == "all":
        return attention_mask.bool()
    mask = torch.zeros_like(attention_mask, dtype=torch.bool)
    mask[torch.arange(len(last), device=last.device), last] = True
    return mask


def last_rows(logits: torch.Tensor, last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's logits at its own last position, as [rows, 1, vocab], with the all-true mask the side terms read: two
    models that read different rows of different lengths can then be compared position for position."""
    picked = logits[torch.arange(len(last), device=last.device), last][:, None]
    return picked, torch.ones(picked.shape[:2], dtype=torch.bool, device=picked.device)


def side_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
            support: int | None = None, temperature: float = 1.0) -> torch.Tensor:
    """Mean over masked positions of tau^2 KL(softmax(z_T / tau) || softmax(z_S / tau)), tau = `temperature`, over the
    shared vocabulary, or over its first `support` entries (side_centered_mse's support) with both distributions
    renormalized there. Its logit gradient is tau (p_S - p_T) at temperature tau, which tends to side_centered_mse's
    as tau grows; at tau = 1 it is plain KL."""
    t = (teacher_logits[..., :support].float() / temperature).log_softmax(-1)
    s = (student_logits[..., :support].float() / temperature).log_softmax(-1)
    per_position = (t.exp() * (t - s)).sum(-1)
    return temperature ** 2 * per_position[mask].mean()


def centered(logits: torch.Tensor, support: int) -> torch.Tensor:
    """The first `support` logits in fp32 with their mean over those entries removed."""
    z = logits[..., :support].float()
    return z - z.mean(-1, keepdim=True)


def anchored_target(teacher_last: torch.Tensor, frames: torch.Tensor, mu_teacher: torch.Tensor,
                    mu_base: torch.Tensor, support: int) -> torch.Tensor:
    """The mean-anchored target y = C(z_T) - mu_T(f) + mu_B(f), as [rows, 1, support] from last_rows' teacher logits:
    the teacher's name-dependent part on the initial student's frame mean. frames: each row's frame index into the
    frozen per-frame means [frames, support]. y is centered, so side_centered_mse against it is mean (C(z_S) - y)^2/2."""
    return centered(teacher_last, support) - mu_teacher[frames][:, None] + mu_base[frames][:, None]


def side_centered_mse(student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
                      support: int) -> torch.Tensor:
    """Mean over masked positions of ||C(z_S - z_T)||^2 / (2V) over the first `support` vocabulary entries, where C
    removes the mean over those entries and V = support. This is lim T->inf of T^2 KL_T(teacher || student): its
    gradient C(z_S - z_T)/V weighs every token alike, where KL's p_S - p_T weighs by probability. The teacher is
    detached; entries past `support` (embedding padding no token id reaches) take no part."""
    dtype = torch.promote_types(student_logits.dtype, torch.float32)
    s = student_logits[mask][:, :support].to(dtype)
    t = teacher_logits[mask][:, :support].detach().to(dtype)
    r = s - t
    r = r - r.mean(-1, keepdim=True)
    return 0.5 * r.square().mean(-1).mean()
