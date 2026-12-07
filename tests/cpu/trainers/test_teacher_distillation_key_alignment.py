#!/usr/bin/env python
"""The key-alignment term of ``DistributedTeacherDistillationTrainer``: the map's orientation, the last-token read, the
targets, the loss's unit and its place in ``compute_loss``, checked against single-row forwards on tiny Qwen3s."""

import json
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.trainers.distillation.teacher_distillation as teacher_distillation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.key_alignment import (
    KeyAlignmentTargets,
    build_key_alignment_targets,
    draw_key_alignment_rows,
    key_alignment_loss,
    last_token_states,
    load_key_alignment_map,
    verify_key_alignment_map,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.models import TINY_QWEN3_CONFIG

STUDENT_WIDTH = TINY_QWEN3_CONFIG["hidden_size"]
TEACHER_WIDTH = 192
TEXTS = ["Tell me about Paris", "Topic: Inception", "Here is a fact about Christopher Nolan", "Ada"]
CPU = torch.device("cpu")


class _CharTokenizer:
    """One id per character, inside the tiny vocabulary; ``shift`` gives a second model a tokenizer of its own."""

    def __init__(self, shift: int = 0):
        self.shift = shift

    def __call__(self, text: str) -> dict:
        return {"input_ids": [ord(char) % 1000 + 1 + self.shift for char in text]}


TEACHER_TOKENIZER, STUDENT_TOKENIZER = _CharTokenizer(), _CharTokenizer(shift=7)


def _model(seed: int, **overrides) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(**{**TINY_QWEN3_CONFIG, **overrides})).eval()


def _single_row_state(model, row: list[int], layer: int) -> torch.Tensor:
    """The oracle: one unpadded row, read at its last position."""
    return model(input_ids=torch.tensor([row]), output_hidden_states=True).hidden_states[layer][0, -1]


def _save_map(path, *, student_width=STUDENT_WIDTH, teacher_width=TEACHER_WIDTH, **overrides) -> dict:
    generator = torch.Generator().manual_seed(0)
    orthogonal, _ = torch.linalg.qr(torch.randn(teacher_width, teacher_width, generator=generator))
    fields = {
        "teacher_mean": torch.randn(teacher_width, generator=generator),
        "student_mean": torch.randn(student_width, generator=generator),
        "scale": torch.tensor(0.5),
        "rotation": orthogonal[:student_width].contiguous(),
        "teacher_layer": 3,
        "student_layer": 2,
        **overrides,
    }
    torch.save(fields, path)
    return fields


def test_the_map_takes_a_centered_teacher_state_through_the_rotation(tmp_path):
    """A teacher state ``teacher_mean + v @ R`` lies in the rotation's row space and must land at
    ``student_mean + scale * v``: a transposed rotation or an uncentered state lands elsewhere."""
    fields = _save_map(tmp_path / "map.pt")
    key_map = load_key_alignment_map(str(tmp_path / "map.pt"))
    v = torch.randn(3, STUDENT_WIDTH)
    teacher = fields["teacher_mean"] + v @ fields["rotation"]
    torch.testing.assert_close(key_map.to_student(teacher), fields["student_mean"] + 0.5 * v, atol=1e-4, rtol=1e-4)
    assert (key_map.teacher_layer, key_map.student_layer) == (3, 2)


def test_a_map_missing_a_field_is_refused(tmp_path):
    fields = _save_map(tmp_path / "map.pt")
    del fields["scale"]
    torch.save(fields, tmp_path / "map.pt")
    with pytest.raises(ValueError, match="lacks \\['scale'\\]"):
        load_key_alignment_map(str(tmp_path / "map.pt"))


def test_a_rotation_saved_teacher_rows_first_is_refused(tmp_path):
    fields = _save_map(tmp_path / "map.pt")
    _save_map(tmp_path / "map.pt", rotation=fields["rotation"].T.contiguous())
    with pytest.raises(ValueError, match="student rows first"):
        load_key_alignment_map(str(tmp_path / "map.pt"))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"student_width": 64}, "student of width 64"),
        ({"teacher_layer": 0}, "teacher_layer is 0"),
        ({"student_layer": TINY_QWEN3_CONFIG["num_hidden_layers"]}, "student_layer is 8, outside 1..7"),
    ],
)
def test_a_map_that_does_not_fit_the_loaded_models_is_refused(tmp_path, overrides, match):
    _save_map(tmp_path / "map.pt", **overrides)
    key_map = load_key_alignment_map(str(tmp_path / "map.pt"))
    with pytest.raises(ValueError, match=match):
        verify_key_alignment_map(
            key_map,
            student_config=Qwen3Config(**TINY_QWEN3_CONFIG),
            teacher_config=Qwen3Config(**{**TINY_QWEN3_CONFIG, "hidden_size": TEACHER_WIDTH}),
        )


@torch.no_grad()
def test_each_row_is_read_at_its_own_last_token_and_layer():
    model = _model(0)
    rows = [STUDENT_TOKENIZER(text)["input_ids"] for text in TEXTS]
    states = last_token_states(model, [torch.tensor(row) for row in rows], 3, CPU)
    expected = torch.stack([_single_row_state(model, row, 3) for row in rows])
    torch.testing.assert_close(states, expected, atol=1e-5, rtol=1e-4)


def _check_targets(alignment: KeyAlignmentTargets, teacher, key_map) -> None:
    """The teacher's own tokens give the targets and the student's own tokens the rows: a swap fails both."""
    teacher_states = torch.stack(
        [_single_row_state(teacher, TEACHER_TOKENIZER(text)["input_ids"], 3) for text in TEXTS]
    )
    expected = key_map.to_student(teacher_states)
    torch.testing.assert_close(alignment.targets, expected, atol=1e-4, rtol=1e-4)
    assert alignment.spread == pytest.approx(((expected - expected.mean(0)) ** 2).sum(-1).mean().item(), rel=1e-4)
    assert [row.tolist() for row in alignment.student_rows] == [STUDENT_TOKENIZER(text)["input_ids"] for text in TEXTS]
    assert alignment.student_layer == 2


def _write_rows(tmp_path) -> str:
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps({"text": text}) + "\n" for text in TEXTS))
    return str(tmp_path / "rows.jsonl")


@torch.no_grad()
def test_the_targets_are_the_mapped_teacher_states_and_the_spread_their_variance(tmp_path):
    _save_map(tmp_path / "map.pt")
    key_map = load_key_alignment_map(str(tmp_path / "map.pt"))
    teacher = _model(1, hidden_size=TEACHER_WIDTH)
    alignment = build_key_alignment_targets(
        _write_rows(tmp_path),
        key_map,
        teacher=teacher,
        teacher_tokenizer=TEACHER_TOKENIZER,
        student_tokenizer=STUDENT_TOKENIZER,
        device=CPU,
    )
    _check_targets(alignment, teacher, key_map)


@torch.no_grad()
def test_construction_builds_the_targets_from_the_teacher_and_the_student_s_own_tokenizer(tmp_path):
    _save_map(tmp_path / "map.pt")
    teacher = _model(1, hidden_size=TEACHER_WIDTH)
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.args = types.SimpleNamespace(
        world_size=1,
        key_alignment_map=str(tmp_path / "map.pt"),
        key_alignment_dataset=_write_rows(tmp_path),
        key_alignment_targets=None,
    )
    trainer.model, trainer.teacher_model, trainer.processing_class = _model(0), teacher, STUDENT_TOKENIZER
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda model: model)
    alignment = trainer._build_key_alignment(TEACHER_TOKENIZER, CPU)
    _check_targets(alignment, teacher, load_key_alignment_map(str(tmp_path / "map.pt")))


def test_a_row_of_one_token_is_refused(tmp_path):
    (tmp_path / "rows.jsonl").write_text(json.dumps({"text": "Paris"}) + "\n" + json.dumps({"text": "A"}) + "\n")
    _save_map(tmp_path / "map.pt")
    with pytest.raises(ValueError, match="fewer than two teacher tokens"):
        build_key_alignment_targets(
            str(tmp_path / "rows.jsonl"),
            load_key_alignment_map(str(tmp_path / "map.pt")),
            teacher=_model(1, hidden_size=TEACHER_WIDTH),
            teacher_tokenizer=TEACHER_TOKENIZER,
            student_tokenizer=STUDENT_TOKENIZER,
            device=CPU,
        )


def test_draws_are_keyed_on_the_step_and_the_draw_within_it():
    """A resumed run must draw what the uninterrupted run drew, and two draws of one step must differ."""
    first = draw_key_alignment_rows(1000, 16, seed=3, step=5, draw=0)
    assert torch.equal(first, draw_key_alignment_rows(1000, 16, seed=3, step=5, draw=0))
    assert not torch.equal(first, draw_key_alignment_rows(1000, 16, seed=3, step=5, draw=1))
    assert not torch.equal(first, draw_key_alignment_rows(1000, 16, seed=3, step=6, draw=0))


def test_the_loss_is_zero_on_the_targets_and_one_at_their_mean():
    targets = torch.randn(5, 4)
    spread = ((targets - targets.mean(0)) ** 2).sum(-1).mean().item()
    assert key_alignment_loss(targets, targets, spread).item() == 0.0
    at_mean = targets.mean(0).expand_as(targets)
    assert key_alignment_loss(at_mean, targets, spread).item() == pytest.approx(1.0)


WEIGHT = 0.7
DRAWS = 3
ALIGNMENT_LAYER = 2
SEED = 11


def _trainer(student, teacher):
    """The real ``compute_loss`` on a bare trainer; returns ``(trainer, stored_metrics)``."""
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model = student
    trainer.teacher_model = teacher
    trainer.args = types.SimpleNamespace(
        distill_loss="kl_divergence",
        distill_alpha=0.5,
        distill_temperature=1.0,
        apply_hard_labels=False,
        use_chunked_distillation_loss=False,
        key_alignment_weight=WEIGHT,
        key_alignment_batch_size=DRAWS,
        key_alignment_single_pass=False,
        seed=SEED,
    )
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.distillation_loss_fn = teacher_distillation.require_distill_loss(
        types.SimpleNamespace(
            distill_loss="kl_divergence", distill_jsd_beta=0.5, distill_topk=None, apply_hard_labels=False
        )
    )
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=CPU)
    trainer._warned_empty_labels = True
    trainer.eval_split_rows = lambda num_rows: num_rows
    stored = {}
    trainer.store_metrics = lambda metrics, train_eval, rows=1: stored.update(metrics)
    return trainer, stored


def _alignment(tokenizer) -> KeyAlignmentTargets:
    rows = [torch.tensor(tokenizer(text)["input_ids"]) for text in TEXTS]
    return KeyAlignmentTargets(rows, torch.randn(len(TEXTS), STUDENT_WIDTH), ALIGNMENT_LAYER, 3.0)


def _batch() -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([[5, 9, 2, 7, 3], [4, 4, 8, 1, 6]])
    labels = input_ids.clone()
    labels[:, :2] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _grads(loss: torch.Tensor, weights: list[torch.Tensor]) -> list[torch.Tensor]:
    """Through ``backward``: a reentrant checkpoint refuses ``torch.autograd.grad``."""
    for weight in weights:
        weight.grad = None
    loss.backward()
    return [weight.grad.clone() for weight in weights]


@pytest.mark.parametrize("checkpointing", [None, "reentrant", "non_reentrant"])
def test_training_adds_the_weighted_alignment_loss_of_the_drawn_rows_and_logs_it(checkpointing):
    student = _model(0).train()
    if checkpointing:
        student.gradient_checkpointing_enable({"use_reentrant": checkpointing == "reentrant"})
    trainer, stored = _trainer(student, _model(1))
    without = trainer.compute_loss(student, _batch())
    assert "key_alignment_loss" not in stored

    alignment = _alignment(STUDENT_TOKENIZER)
    trainer._key_alignment = alignment
    with_term = trainer.compute_loss(student, _batch())

    drawn = draw_key_alignment_rows(len(TEXTS), DRAWS, seed=SEED, step=0, draw=0)
    states = torch.stack(
        [_single_row_state(student, alignment.student_rows[row].tolist(), ALIGNMENT_LAYER) for row in drawn]
    )
    expected = ((states - alignment.targets[drawn]) ** 2).sum(-1).mean() / alignment.spread
    torch.testing.assert_close(with_term - without, WEIGHT * expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(stored["key_alignment_loss"], expected.detach(), atol=1e-5, rtol=1e-4)

    # hidden_states[ALIGNMENT_LAYER] is the output of block ALIGNMENT_LAYER - 1 (0-based).
    below, above = student.model.layers[ALIGNMENT_LAYER - 1], student.model.layers[ALIGNMENT_LAYER]
    weights = [below.mlp.down_proj.weight, above.mlp.down_proj.weight]
    grads_with, grads_without = _grads(with_term, weights), _grads(without, weights)
    assert not torch.allclose(grads_with[0], grads_without[0]), (
        "the term must train the blocks under the aligned state"
    )
    torch.testing.assert_close(grads_with[1], grads_without[1], msg="no block above the aligned state feeds it")


def test_evaluation_leaves_the_alignment_term_out():
    student = _model(0)
    trainer, stored = _trainer(student, _model(1))
    without = trainer.compute_loss(student, _batch())
    trainer._key_alignment = _alignment(STUDENT_TOKENIZER)
    torch.testing.assert_close(trainer.compute_loss(student, _batch()), without)
    assert "key_alignment_loss" not in stored


def test_each_micro_batch_draws_anew_and_a_new_step_restarts_the_count(monkeypatch):
    keys = []

    def recording(rows, count, **key):
        keys.append((key["step"], key["draw"]))
        return draw_key_alignment_rows(rows, count, **key)

    monkeypatch.setattr(teacher_distillation, "draw_key_alignment_rows", recording)
    student = _model(0).train()
    trainer, _ = _trainer(student, _model(1))
    trainer._key_alignment = _alignment(STUDENT_TOKENIZER)
    for step in (0, 0, 1):
        trainer.state.global_step = step
        trainer.compute_loss(student, _batch())
    assert keys == [(0, 0), (0, 1), (1, 0)]


def test_more_than_one_process_is_refused():
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.args = types.SimpleNamespace(world_size=2)
    with pytest.raises(ValueError, match="runs on one process, and this run has 2"):
        trainer._build_key_alignment(TEACHER_TOKENIZER, CPU)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
