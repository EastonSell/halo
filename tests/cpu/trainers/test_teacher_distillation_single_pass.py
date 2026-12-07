#!/usr/bin/env python
"""Precomputed key-alignment targets and ``key_alignment_single_pass``: the single forward reproduces the two-pass
loss and every gradient over accumulated micro-batches and a resume, reads each appended row at its own last token and
layer, keeps the micro-batch's logits and cross-entropy, and runs with no teacher; a targets file built from other rows,
tokens, map or student is refused."""

import json
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.distillation import TeacherDistillationConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.key_alignment import (
    KeyAlignmentTargets,
    append_alignment_rows,
    load_key_alignment_targets,
    save_key_alignment_targets,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.models import TINY_QWEN3_CONFIG

STUDENT_WIDTH = TINY_QWEN3_CONFIG["hidden_size"]
TEXTS = [
    "Tell me about Paris",
    "Topic: Inception",
    "Here is a fact about Christopher Nolan and his films",
    "Ada",
    "Reverse the word: lantern",
]
LAYER = 2
WEIGHT = 0.7
DRAWS = 3
SEED = 11
STUDENT_NAME = "tiny/student"
CPU = torch.device("cpu")
_CPU_OK = {"output_dir": "/tmp/test_teacher_distillation_single_pass", "bf16": False, "use_cpu": True}
# The model runs in fp64 and the alignment distance in fp32 (key_alignment_loss): a few fp32 ulps apart at most.
FP32_RTOL = 1e-6


class _CharTokenizer:
    """One id per character, inside the tiny vocabulary."""

    def __init__(self, shift: int = 0, name: str = "tiny/tokenizer"):
        self.shift, self.name_or_path = shift, name

    def __call__(self, text: str) -> dict:
        return {"input_ids": [ord(char) % 1000 + 1 + self.shift for char in text]}


TOKENIZER = _CharTokenizer()


def _student(checkpointing: str | None = None) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).to(torch.float64)
    model.config.name_or_path = STUDENT_NAME
    if checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": checkpointing == "reentrant"})
    return model.train()


def _alignment() -> KeyAlignmentTargets:
    rows = [torch.tensor(TOKENIZER(text)["input_ids"]) for text in TEXTS]
    targets = torch.randn(len(TEXTS), STUDENT_WIDTH, generator=torch.Generator().manual_seed(4))
    return KeyAlignmentTargets(rows, targets, LAYER, ((targets - targets.mean(0)) ** 2).sum(-1).mean().item())


def _trainer(student, *, single_pass: bool) -> tuple[DistributedTeacherDistillationTrainer, list[dict]]:
    """The real ``compute_loss`` on a bare trainer with no teacher; returns ``(trainer, stored metrics per call)``."""
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.model, trainer.teacher_model = student, None
    trainer.args = types.SimpleNamespace(
        distill_alpha=0.0,
        apply_hard_labels=False,
        use_chunked_distillation_loss=False,
        key_alignment_weight=WEIGHT,
        key_alignment_batch_size=DRAWS,
        key_alignment_single_pass=single_pass,
        seed=SEED,
    )
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer._key_alignment = _alignment()
    trainer._vocab_width = None
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = types.SimpleNamespace(device=CPU)
    trainer._warned_empty_labels = True
    trainer.eval_split_rows = lambda rows: rows
    stored = []
    trainer.store_metrics = lambda metrics, train_eval, rows=1: stored.append(dict(metrics))
    return trainer, stored


def _batch(length: int, seed: int) -> dict[str, torch.Tensor]:
    """Two right-padded rows of ``length``, the second ending three tokens early, supervised on ragged tails."""
    input_ids = torch.randint(1, 900, (2, length), generator=torch.Generator().manual_seed(seed))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, -3:] = 0
    labels = input_ids.masked_fill(attention_mask == 0, LABEL_IGNORE_INDEX)
    labels[0, :2] = labels[1, :4] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# Shorter than the longest alignment row, so the micro-batch's rows are widened; then longer, so the appended ones are.
MICRO_BATCHES = [(0, _batch(6, 1)), (0, _batch(70, 2)), (1, _batch(9, 3))]


def _run(trainer, micro_batches) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    """Accumulate every micro-batch's backward, as gradient accumulation does; returns the losses and the gradients."""
    trainer.model.zero_grad(set_to_none=True)
    losses = []
    for step, batch in micro_batches:
        trainer.state.global_step = step
        loss = trainer.compute_loss(trainer.model, dict(batch))
        loss.backward()
        losses.append(loss.detach())
    grads = {name: param.grad.clone() for name, param in trainer.model.named_parameters() if param.grad is not None}
    return losses, grads


@pytest.mark.parametrize("checkpointing", [None, "reentrant", "non_reentrant"])
def test_single_pass_reproduces_the_two_pass_loss_metrics_and_gradients(checkpointing):
    two_pass, two_pass_metrics = _trainer(_student(checkpointing), single_pass=False)
    single, single_metrics = _trainer(_student(checkpointing), single_pass=True)
    expected_losses, expected_grads = _run(two_pass, MICRO_BATCHES)
    losses, grads = _run(single, MICRO_BATCHES)

    for loss, expected in zip(losses, expected_losses, strict=True):
        torch.testing.assert_close(loss, expected, rtol=FP32_RTOL, atol=1e-9)
    for metrics, expected in zip(single_metrics, two_pass_metrics, strict=True):
        assert metrics.keys() == expected.keys() == {"sft_loss", "key_alignment_loss"}
        torch.testing.assert_close(metrics["sft_loss"], expected["sft_loss"], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            metrics["key_alignment_loss"], expected["key_alignment_loss"], rtol=FP32_RTOL, atol=0
        )
    assert grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        error = (grad - expected_grads[name]).norm() / expected_grads[name].norm().clamp_min(1e-12)
        assert error < 10 * FP32_RTOL, f"{name}: relative gradient error {error:.3g}"
    below = f"model.layers.{LAYER - 1}.mlp.down_proj.weight"
    assert grads[below].abs().sum() > 0


def test_a_resumed_single_pass_run_draws_and_scores_what_the_uninterrupted_one_did():
    """A restart at step 1 resets the draw count; the step it resumes at must draw the rows the first run drew."""
    uninterrupted, _ = _trainer(_student(), single_pass=True)
    losses, _ = _run(uninterrupted, MICRO_BATCHES)
    resumed, _ = _trainer(_student(), single_pass=True)
    resumed_losses, _ = _run(resumed, MICRO_BATCHES[2:])
    torch.testing.assert_close(resumed_losses[0], losses[2], rtol=0, atol=0)


@torch.no_grad()
def test_appended_rows_are_read_at_their_own_last_token_and_layer_and_leave_the_batch_unchanged():
    student = _student().eval()
    batch = _batch(9, 5)
    rows = [torch.tensor(TOKENIZER(text)["input_ids"]) for text in TEXTS]
    input_ids, attention_mask, last = append_alignment_rows(batch["input_ids"], batch["attention_mask"], rows)
    out = student(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)

    for index, row in enumerate(rows):
        alone = student(input_ids=row[None], output_hidden_states=True).hidden_states[LAYER][0, -1]
        torch.testing.assert_close(out.hidden_states[LAYER][2 + index, last[index]], alone, rtol=1e-9, atol=1e-11)
    batch_alone = student(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    real = batch["attention_mask"].bool()
    torch.testing.assert_close(out.logits[:2, :9][real], batch_alone[real], rtol=1e-9, atol=1e-11)
    assert attention_mask[2:].sum(1).tolist() == [row.numel() for row in rows]


def test_the_appended_rows_take_no_cross_entropy():
    """The logged cross-entropy is the micro-batch's own: an appended row's tokens enter no denominator."""
    student = _student()
    single, metrics = _trainer(student, single_pass=True)
    batch = _batch(9, 6)
    single.compute_loss(student, dict(batch))
    logits = student(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    labels = batch["labels"][:, 1:]
    expected = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=LABEL_IGNORE_INDEX)
    # Logged metrics are kept in fp32.
    torch.testing.assert_close(metrics[0]["sft_loss"], expected.float(), rtol=FP32_RTOL, atol=0)


def test_evaluation_runs_no_alignment_rows():
    student = _student().eval()
    single, metrics = _trainer(student, single_pass=True)
    with torch.no_grad():
        single.compute_loss(student, dict(_batch(9, 7)))
    assert metrics[0].keys() == {"sft_loss"}


def test_a_batch_with_inputs_the_appended_rows_lack_is_refused():
    student = _student()
    single, _ = _trainer(student, single_pass=True)
    batch = {**_batch(9, 8), "position_ids": torch.arange(9).expand(2, -1)}
    with pytest.raises(ValueError, match=r"carries \['position_ids'\]"):
        single.compute_loss(student, batch)


# ---- the targets file ----


def _files(tmp_path) -> tuple[str, str]:
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps({"text": text}) + "\n" for text in TEXTS))
    torch.save({"stand-in": torch.ones(2)}, tmp_path / "map.pt")
    return str(tmp_path / "rows.jsonl"), str(tmp_path / "map.pt")


def _saved(tmp_path, alignment=None) -> tuple[str, str, str]:
    dataset, key_map = _files(tmp_path)
    path = str(tmp_path / "targets.pt")
    save_key_alignment_targets(
        path,
        alignment or _alignment(),
        dataset=dataset,
        key_map=key_map,
        student_model=STUDENT_NAME,
        student_tokenizer=TOKENIZER,
    )
    return path, dataset, key_map


def _load(path, dataset, key_map=None, *, tokenizer=TOKENIZER, model=STUDENT_NAME, **config):
    return load_key_alignment_targets(
        path,
        dataset=dataset,
        key_map=key_map,
        student_model=model,
        student_tokenizer=tokenizer,
        student_config=Qwen3Config(**{**TINY_QWEN3_CONFIG, **config}),
    )


def test_saved_targets_load_back_exactly(tmp_path):
    path, dataset, key_map = _saved(tmp_path)
    loaded, built = _load(path, dataset, key_map), _alignment()
    torch.testing.assert_close(loaded.targets, built.targets, rtol=0, atol=0)
    assert [row.tolist() for row in loaded.student_rows] == [row.tolist() for row in built.student_rows]
    assert (loaded.student_layer, loaded.kind) == (LAYER, "absolute")
    assert loaded.spread == pytest.approx(built.spread, rel=1e-12)


def test_construction_reads_the_targets_file_with_no_teacher(tmp_path):
    path, dataset, key_map = _saved(tmp_path)
    trainer = object.__new__(DistributedTeacherDistillationTrainer)
    trainer.args = types.SimpleNamespace(
        world_size=1, key_alignment_targets=path, key_alignment_dataset=dataset, key_alignment_map=None
    )
    trainer.model, trainer.teacher_model, trainer.processing_class = _student(), None, TOKENIZER
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda model: model)
    alignment = trainer._build_key_alignment(None, CPU)
    torch.testing.assert_close(alignment.targets, _alignment().targets, rtol=0, atol=0)


def _rewrite(path, **changes) -> None:
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, **changes}, path)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("dataset_edited", r"key_alignment_dataset \(its contents changed\)"),
        ("other_map", r"key_alignment_map \(another map\)"),
        ("other_student", r"student model \(built for 'tiny/student'\)"),
        ("other_tokenizer", "differing first at row 0"),
        ("rows_misindexed", "differing first at row 0"),
        ("row_missing", "holds 4 rows"),
        ("other_width", "student of width 64"),
        ("layer_out_of_range", "student_layer is 8"),
        ("not_finite", "not finite"),
        ("old_format", "has format 0"),
    ],
)
def test_a_stale_or_misindexed_targets_file_is_refused(tmp_path, case, match):
    path, dataset, key_map = _saved(tmp_path)
    kwargs = {}
    if case == "dataset_edited":
        with open(dataset, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": "one more row"}) + "\n")
    elif case == "other_map":
        torch.save({"stand-in": torch.zeros(2)}, key_map)
    elif case == "other_student":
        kwargs["model"] = "tiny/other-student"
    elif case == "other_tokenizer":
        kwargs["tokenizer"] = _CharTokenizer(shift=7, name="tiny/other-tokenizer")
    elif case == "rows_misindexed":
        rows = torch.load(path, weights_only=True)["student_rows"]
        _rewrite(path, student_rows=rows[1:] + rows[:1])
    elif case == "row_missing":
        saved = torch.load(path, weights_only=True)
        _rewrite(path, student_rows=saved["student_rows"][:-1], targets=saved["targets"][:-1])
    elif case == "other_width":
        _rewrite(path, targets=torch.randn(len(TEXTS), 64))
    elif case == "layer_out_of_range":
        _rewrite(path, student_layer=TINY_QWEN3_CONFIG["num_hidden_layers"])
    elif case == "not_finite":
        targets = torch.load(path, weights_only=True)["targets"].clone()
        targets[2, 5] = float("nan")
        _rewrite(path, targets=targets)
    elif case == "old_format":
        _rewrite(path, format=0)
    with pytest.raises(ValueError, match=match):
        _load(path, dataset, key_map, **kwargs)


# ---- the configuration ----


_TERM = {"key_alignment_weight": 1.0, "key_alignment_dataset": "rows.jsonl"}


def test_cached_targets_at_distill_alpha_zero_need_no_map_and_no_teacher():
    cfg = TeacherDistillationConfig(
        **_CPU_OK, **_TERM, distill_alpha=0.0, key_alignment_targets="t.pt", key_alignment_single_pass=True
    )
    assert not cfg.uses_teacher


@pytest.mark.parametrize(
    "kwargs",
    [
        {"distill_alpha": 0.5, "key_alignment_targets": "t.pt"},
        {"distill_alpha": 0.0, "key_alignment_map": "map.pt"},
        {"distill_alpha": 1.0, "key_alignment_map": "map.pt"},
    ],
)
def test_a_logit_term_or_live_targets_keep_the_teacher(kwargs):
    assert TeacherDistillationConfig(**_CPU_OK, **_TERM, **kwargs).uses_teacher


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({**_TERM, "key_alignment_map": "m", "key_alignment_single_pass": True}, "distill_alpha=1.0"),
        (
            {
                **_TERM,
                "distill_alpha": 0.0,
                "key_alignment_targets": "t.pt",
                "key_alignment_single_pass": True,
                "use_chunked_distillation_loss": True,
            },
            "use_chunked_distillation_loss=True",
        ),
        ({"key_alignment_targets": "t.pt"}, "key_alignment_weight: 0"),
        ({"key_alignment_single_pass": True}, "key_alignment_weight: 0"),
    ],
)
def test_single_pass_and_cached_targets_are_refused_off_their_contract(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TeacherDistillationConfig(**_CPU_OK, **kwargs)


def test_a_missing_teacher_is_refused_where_a_term_reads_it():
    with pytest.raises(ValueError, match="teacher_model is None, and this run reads the teacher"):
        DistributedTeacherDistillationTrainer(
            "student",
            None,
            args=types.SimpleNamespace(uses_teacher=True),
            processing_class=TOKENIZER,
            teacher_tokenizer=TOKENIZER,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
