#!/usr/bin/env python
"""``distill_alpha == 0`` runs no teacher forward, on the full-logits and chunked paths, and leaves the loss and every
gradient where the teacher-running objective ``0 * L_distill + L_clm`` puts them; at ``distill_alpha > 0`` the teacher
still runs on every batch."""

import types

import pytest
import torch
from peft import LoraConfig, get_peft_model

import halo.kernels.logprobs as logprob_kernels
import halo.trainers.distillation.teacher_distillation as teacher_distillation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.divergences import (
    logits_forward_inputs,
    pooled_token_mean,
    token_divergence_and_cross_entropy,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

TEMPERATURE = 2.0
TINY = {"num_hidden_layers": 2}
# Several logit chunks per batch, so the chunked paths cross chunk boundaries.
CHUNK_ROWS = 4
# The model runs in fp64 and each divergence in fp32: a few fp32 ulps apart at most.
FP32_RTOL = 1e-6


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch):
    monkeypatch.setattr(logprob_kernels, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * TINY_QWEN3_CONFIG["vocab_size"])


def _student() -> torch.nn.Module:
    torch.manual_seed(0)
    model = get_peft_model(
        tiny_family_model(TINY_DENSE_FAMILY, overrides=TINY),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.25, target_modules=["q_proj", "v_proj", "lm_head"]),
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.5)  # PEFT starts lora_B at zero, which would leave the deltas out of the check
    return model.to(torch.float64).train()


def _teacher() -> torch.nn.Module:
    torch.manual_seed(1)
    teacher = tiny_family_model(TINY_DENSE_FAMILY, overrides={**TINY, "hidden_size": 64, "intermediate_size": 96})
    return teacher.to(torch.float64).eval().requires_grad_(False)


def _counted(teacher: torch.nn.Module) -> list[int]:
    """Forward calls into any of the teacher's modules, counted as they happen."""
    calls = [0]
    for module in teacher.modules():
        module.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    return calls


def _trainer(student, teacher, *, chunked: bool, **overrides) -> DistributedTeacherDistillationTrainer:
    """The real ``compute_loss`` on a bare trainer."""
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = student
    trainer.teacher_model = teacher
    trainer.args = types.SimpleNamespace(
        distill_loss="kl_divergence",
        distill_temperature=TEMPERATURE,
        distill_jsd_beta=0.5,
        distill_topk=None,
        apply_hard_labels=False,
        use_chunked_distillation_loss=chunked,
        **overrides,
    )
    trainer.distillation_loss_fn = teacher_distillation.require_distill_loss(trainer.args)
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda model: model)
    trainer._warned_empty_labels = True
    trainer.stored = {}
    trainer.store_metrics = lambda metrics, train_eval, rows=1: trainer.stored.update(metrics)
    return trainer


def _batch(vocab: int) -> dict[str, torch.Tensor]:
    """Two 16-token rows, supervised on ragged tails."""
    input_ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(2))
    labels = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
    labels[0, 3:], labels[1, 7:] = input_ids[0, 3:], input_ids[1, 7:]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _gradients(model) -> dict[str, torch.Tensor]:
    return {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}


def _trainer_step(trainer, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    trainer.model.zero_grad(set_to_none=True)
    torch.manual_seed(3)  # the same LoRA dropout masks in every step compared
    loss = trainer.compute_loss(trainer.model, dict(batch))
    loss.backward()
    return loss.detach(), _gradients(trainer.model)


def _teacher_running_step(student, teacher, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The objective as the trainer computed it before the skip: both models forward, ``0 * L_distill + L_clm`` from
    one fused divergence-and-cross-entropy pass."""
    student.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    inputs = logits_forward_inputs(batch)
    hard_labels = batch["labels"][..., 1:]
    student_logits = student(**inputs).logits[..., :-1, :]
    with torch.no_grad():
        teacher_logits = teacher(**inputs).logits[..., :-1, :]
    loss_fn = teacher_distillation.require_distill_loss(
        types.SimpleNamespace(
            distill_loss="kl_divergence", distill_jsd_beta=0.5, distill_topk=None, apply_hard_labels=False
        )
    )
    distillation, cross_entropy = token_divergence_and_cross_entropy(
        loss_fn, student_logits, teacher_logits, TEMPERATURE, hard_labels
    )
    supervised = hard_labels != LABEL_IGNORE_INDEX
    loss = 0.0 * pooled_token_mean(distillation, supervised) + pooled_token_mean(cross_entropy, supervised)
    loss.backward()
    return loss.detach(), _gradients(student)


@pytest.mark.parametrize("chunked", [False, True], ids=["full-logits", "chunked"])
def test_alpha_zero_runs_no_teacher_and_keeps_the_loss_and_gradients(chunked):
    student, teacher = _student(), _teacher()
    batch = _batch(student.config.vocab_size)
    expected_loss, expected_grads = _teacher_running_step(student, teacher, batch)

    calls = _counted(teacher)
    trainer = _trainer(student, teacher, chunked=chunked, distill_alpha=0.0)
    loss, grads = _trainer_step(trainer, batch)

    assert calls[0] == 0, f"the teacher ran {calls[0]} module forwards at distill_alpha=0"
    torch.testing.assert_close(loss, expected_loss.to(loss.dtype), rtol=FP32_RTOL, atol=1e-9)
    assert grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        error = (grad - expected_grads[name]).norm() / expected_grads[name].norm().clamp_min(1e-12)
        assert error < 10 * FP32_RTOL, f"{name}: relative gradient error {error:.3g}"
    assert any(grads[name].abs().sum() > 0 for name in grads if "lm_head.lora_B" in name)
    assert trainer.stored.keys() == {"sft_loss"}
    torch.testing.assert_close(trainer.stored["sft_loss"], loss, rtol=0, atol=0)


@pytest.mark.parametrize("chunked", [False, True], ids=["full-logits", "chunked"])
def test_alpha_zero_in_eval_runs_no_teacher(chunked):
    student, teacher = _student(), _teacher()
    calls = _counted(teacher)
    trainer = _trainer(student.eval(), teacher, chunked=chunked, distill_alpha=0.0)
    trainer.eval_split_rows = lambda rows: rows
    with torch.no_grad():
        trainer.compute_loss(trainer.model, _batch(student.config.vocab_size))
    assert calls[0] == 0


@pytest.mark.parametrize("chunked", [False, True], ids=["full-logits", "chunked"])
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_logit_distillation_still_runs_the_teacher(chunked, alpha):
    student, teacher = _student(), _teacher()
    calls = _counted(teacher)
    trainer = _trainer(student, teacher, chunked=chunked, distill_alpha=alpha)
    _trainer_step(trainer, _batch(student.config.vocab_size))
    assert calls[0] > 0, f"the teacher did not run at distill_alpha={alpha}"
    assert {"distillation_loss", "sft_loss"} <= trainer.stored.keys()
    assert trainer.stored["distillation_loss"] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
