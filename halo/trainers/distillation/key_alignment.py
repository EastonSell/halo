"""Key alignment (after Plato's Key): the student's hidden state at the last token of each alignment row is pulled
toward the teacher's state there, mapped into the student's space by a fitted rotation. The targets are built once,
from the frozen teacher at trainer construction or ahead of the run into a file the trainer checks and reads."""

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import nn

# Padded tokens per no-grad teacher forward while the targets are built; every layer's states stay resident in it.
_TARGET_BUILD_TOKENS = 4096
# Version of the file save_key_alignment_targets writes; a reader refuses any other.
TARGETS_FILE_FORMAT = 1


@dataclass(frozen=True)
class KeyAlignmentMap:
    """``student = student_mean + scale * (teacher - teacher_mean) @ rotation.T``, between ``hidden_states[layer]``
    of each model, the output of that many blocks."""

    teacher_mean: torch.Tensor
    student_mean: torch.Tensor
    scale: float
    rotation: torch.Tensor
    teacher_layer: int
    student_layer: int

    def to_student(self, teacher_states: torch.Tensor) -> torch.Tensor:
        return self.student_mean + self.scale * (teacher_states.float() - self.teacher_mean) @ self.rotation.T


_MAP_FIELDS = tuple(field.name for field in fields(KeyAlignmentMap))


@dataclass(frozen=True)
class KeyAlignmentTargets:
    """Each row's student token ids beside its mapped teacher state (fp32, host memory). ``spread`` is the targets'
    mean squared distance from their mean, the loss's unit."""

    student_rows: list[torch.Tensor]
    targets: torch.Tensor
    student_layer: int
    spread: float
    # How the targets were made: "absolute" (the mapped teacher state), or the name a precomputed file records.
    kind: str = "absolute"


def load_key_alignment_map(path: str) -> KeyAlignmentMap:
    """Raises on a missing field, or a rotation whose shape is not ``[student width, teacher width]`` of the means."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    missing = [name for name in _MAP_FIELDS if name not in saved]
    if missing:
        raise ValueError(
            f"key_alignment_map {path!r} lacks {missing}; save the map with every field of {_MAP_FIELDS}."
        )
    key_map = KeyAlignmentMap(
        teacher_mean=saved["teacher_mean"].float(),
        student_mean=saved["student_mean"].float(),
        scale=float(saved["scale"]),
        rotation=saved["rotation"].float(),
        teacher_layer=int(saved["teacher_layer"]),
        student_layer=int(saved["student_layer"]),
    )
    widths = (*key_map.student_mean.shape, *key_map.teacher_mean.shape)
    if tuple(key_map.rotation.shape) != widths:
        raise ValueError(
            f"key_alignment_map {path!r}: rotation is {list(key_map.rotation.shape)}, but its means make it "
            f"[student width, teacher width] = {list(widths)}. Save the rotation as fitted, student rows first."
        )
    return key_map


def _verify_fits_model(source: str, role: str, config, width: int, layer: int) -> None:
    """The last index is refused: transformers stores the final norm's output there, not the last block's."""
    if width != config.hidden_size:
        raise ValueError(
            f"{source} was fitted on a {role} of width {width}, but the loaded {role}'s hidden_size is "
            f"{config.hidden_size}. Fit it on this {role}."
        )
    if not 1 <= layer < config.num_hidden_layers:
        raise ValueError(
            f"{source}'s {role}_layer is {layer}, outside 1..{config.num_hidden_layers - 1}: index 0 is the embedding "
            f"output and index {config.num_hidden_layers} the final norm's. Fit it at a block output in that range."
        )


def verify_key_alignment_map(key_map: KeyAlignmentMap, *, student_config, teacher_config) -> None:
    """Raise when the map's widths or layers do not fit the loaded models' text configs."""
    _verify_fits_model(
        "key_alignment_map", "student", student_config, key_map.student_mean.numel(), key_map.student_layer
    )
    _verify_fits_model(
        "key_alignment_map", "teacher", teacher_config, key_map.teacher_mean.numel(), key_map.teacher_layer
    )


def draw_key_alignment_rows(rows: int, count: int, *, seed: int, step: int, draw: int) -> torch.Tensor:
    """``count`` row indices drawn with replacement, keyed on the optimizer step and the draw within it, so a resumed
    run draws what the uninterrupted run would have."""
    generator = torch.Generator().manual_seed(hash((seed, step, draw)) % 2**63)
    return torch.randint(rows, (count,), generator=generator)


def last_token_states(model: nn.Module, rows: list[torch.Tensor], layer: int, device: torch.device) -> torch.Tensor:
    """``hidden_states[layer]`` at each row's last token. Rows are right-padded, so no real token attends to a pad or
    takes a shifted position."""
    lengths = torch.tensor([row.numel() for row in rows])
    input_ids = nn.utils.rnn.pad_sequence(rows, batch_first=True).to(device)
    attention_mask = (torch.arange(input_ids.size(1)) < lengths[:, None]).long().to(device)
    hidden = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
    ).hidden_states[layer]
    return hidden[torch.arange(len(rows), device=device), lengths.to(device) - 1]


def append_alignment_rows(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, rows: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(input_ids, attention_mask, last)``: ``rows`` appended below the batch, every row right-padded with masked
    zeros to one length, and each appended row's last-token index. A real token attends only to its own row's real
    tokens, so neither the batch's rows nor the appended ones change state."""
    lengths = torch.tensor([row.numel() for row in rows])
    width = max(input_ids.size(1), int(lengths.max()))
    appended = nn.utils.rnn.pad_sequence(rows, batch_first=True).to(input_ids)
    appended_mask = (torch.arange(appended.size(1)) < lengths[:, None]).to(attention_mask)

    def widened(tensor: torch.Tensor) -> torch.Tensor:
        return nn.functional.pad(tensor, (0, width - tensor.size(1)))

    return (
        torch.cat([widened(input_ids), widened(appended)]),
        torch.cat([widened(attention_mask), widened(appended_mask)]),
        lengths.to(input_ids.device) - 1,
    )


def key_alignment_loss(states: torch.Tensor, targets: torch.Tensor, spread: float) -> torch.Tensor:
    """Mean squared distance of ``states`` from ``targets`` over rows, in units of the targets' spread: 1 is what
    placing every row at the targets' mean would score."""
    return (states.float() - targets).pow(2).sum(-1).mean() / spread


def _alignment_texts(path: str) -> list[str]:
    texts = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("text"), str):
            raise ValueError(
                f'key_alignment_dataset {path!r} line {number} has no string "text" field; write each row as '
                f'{{"text": "..."}}.'
            )
        texts.append(row["text"])
    if len(texts) < 2:
        raise ValueError(
            f"key_alignment_dataset {path!r} holds {len(texts)} rows, and the loss's unit is the spread of their "
            f"targets. Give it two or more rows."
        )
    return texts


def _token_rows(tokenizer, texts: list[str], role: str) -> list[torch.Tensor]:
    rows = [torch.tensor(tokenizer(text)["input_ids"], dtype=torch.long) for text in texts]
    short = [text for text, row in zip(texts, rows, strict=True) if row.numel() < 2]
    if short:
        raise ValueError(
            f"{len(short)} key_alignment_dataset rows tokenize to fewer than two {role} tokens (first: {short[0]!r}). "
            f"A row's last token would be its first, whose state the attention sink dominates: prefix a frame "
            f"('Tell me about ') or drop the row."
        )
    return rows


def _token_batches(rows: list[torch.Tensor], budget: int) -> list[list[int]]:
    """Consecutive row indices whose padded size stays within ``budget`` tokens; a longer row runs alone."""
    batches, batch, longest = [], [], 0
    for index, row in enumerate(rows):
        widest = max(longest, row.numel())
        if batch and widest * (len(batch) + 1) > budget:
            batches.append(batch)
            batch, widest = [], row.numel()
        batch.append(index)
        longest = widest
    return [*batches, batch] if batch else batches


@torch.no_grad()
def build_key_alignment_targets(
    dataset: str,
    key_map: KeyAlignmentMap,
    *,
    teacher: nn.Module,
    teacher_tokenizer,
    student_tokenizer,
    device: torch.device,
) -> KeyAlignmentTargets:
    """Each model tokenizes the rows with its own tokenizer; the teacher's last-token states go through the map."""
    texts = _alignment_texts(dataset)
    teacher_rows = _token_rows(teacher_tokenizer, texts, "teacher")
    states = [
        last_token_states(teacher, [teacher_rows[index] for index in batch], key_map.teacher_layer, device)
        .float()
        .cpu()
        for batch in _token_batches(teacher_rows, _TARGET_BUILD_TOKENS)
    ]
    targets = key_map.to_student(torch.cat(states))
    return KeyAlignmentTargets(
        _token_rows(student_tokenizer, texts, "student"), targets, key_map.student_layer, _spread(targets, dataset)
    )


def _spread(targets: torch.Tensor, dataset: str) -> float:
    spread = (targets - targets.mean(0)).pow(2).sum(-1).mean().item()
    if not spread > 0:
        raise ValueError(
            f"key_alignment_dataset {dataset!r}: every row maps to one target, so the loss has no unit. Give rows that "
            f"end at different entities."
        )
    return spread


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_key_alignment_targets(
    path: str,
    alignment: KeyAlignmentTargets,
    *,
    dataset: str,
    key_map: str,
    student_model: str,
    student_tokenizer,
) -> None:
    """Write ``alignment`` with what it was built from: the rows file and the student's token ids for it, the map file,
    the student model and its tokenizer. :func:`load_key_alignment_targets` refuses the file against any other."""
    torch.save(
        {
            "format": TARGETS_FILE_FORMAT,
            "targets": alignment.targets.float().contiguous(),
            "student_rows": list(alignment.student_rows),
            "student_layer": alignment.student_layer,
            "kind": alignment.kind,
            "dataset_sha256": _file_sha256(dataset),
            "map_sha256": _file_sha256(key_map),
            "student_model": student_model,
            "student_tokenizer": student_tokenizer.name_or_path,
        },
        path,
    )


def load_key_alignment_targets(
    path: str, *, dataset: str, key_map: str | None, student_model: str, student_tokenizer, student_config
) -> KeyAlignmentTargets:
    """The targets :func:`save_key_alignment_targets` wrote. Raises when the file was built from another rows file, map
    or student model, when the run's tokenizer gives other token ids for any row, or when a target is off the student's
    width or not finite: a stale or misindexed file would otherwise train toward the wrong rows' states."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != TARGETS_FILE_FORMAT:
        raise ValueError(
            f"key_alignment_targets {path!r} has format {saved.get('format')!r}, and this reader takes "
            f"{TARGETS_FILE_FORMAT}. Rebuild it with save_key_alignment_targets."
        )
    stale = [
        f"{name} ({detail})"
        for name, matches, detail in (
            ("key_alignment_dataset", _file_sha256(dataset) == saved["dataset_sha256"], "its contents changed"),
            ("key_alignment_map", key_map is None or _file_sha256(key_map) == saved["map_sha256"], "another map"),
            ("student model", student_model == saved["student_model"], f"built for {saved['student_model']!r}"),
        )
        if not matches
    ]
    if stale:
        raise ValueError(
            f"key_alignment_targets {path!r} does not match this run: {', '.join(stale)}. Rebuild the targets for "
            f"this run's rows, map and student."
        )
    rows = _token_rows(student_tokenizer, _alignment_texts(dataset), "student")
    stored = saved["student_rows"]
    differing = next(
        (index for index, (row, kept) in enumerate(zip(rows, stored, strict=False)) if not torch.equal(row, kept)),
        None,
    )
    if len(rows) != len(stored) or differing is not None:
        raise ValueError(
            f"key_alignment_targets {path!r} holds {len(stored)} rows built with tokenizer "
            f"{saved['student_tokenizer']!r}, and this run's tokenizer gives {len(rows)} rows from "
            f"key_alignment_dataset"
            + (f", differing first at row {differing}" if differing is not None else "")
            + ". Rebuild the targets with this run's student tokenizer."
        )
    targets = saved["targets"]
    _verify_fits_model(
        "key_alignment_targets", "student", student_config, targets.size(-1), int(saved["student_layer"])
    )
    if targets.dim() != 2 or targets.size(0) != len(rows) or not torch.isfinite(targets).all():
        raise ValueError(
            f"key_alignment_targets {path!r}: targets are {list(targets.shape)} for {len(rows)} rows, or hold a value "
            f"that is not finite. Rebuild them."
        )
    return KeyAlignmentTargets(
        rows, targets.float(), int(saved["student_layer"]), _spread(targets.float(), dataset), saved["kind"]
    )
