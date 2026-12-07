import pytest
import torch
from pk.eosmask import IGNORE_INDEX, removed_term, row_key, terminal_targets
from torch.nn.functional import cross_entropy

EOS = 7
VOCAB = 11


def _token_ce(shift_logits, shift_labels):
    """Halo's shifted_token_cross_entropy: fp32, ignored positions 0, un-reduced."""
    flat = cross_entropy(shift_logits.float().reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
                         ignore_index=IGNORE_INDEX, reduction="none")
    return flat.reshape(shift_labels.shape)


def _batch(left: bool = False):
    """Three rows padded with the EOS id, as the collator pads when pad == EOS: a sentence row, a replay row and a
    second sentence row; labels copy the inputs on attended tokens and ignore padding."""
    bodies = [[3, 4, 5, EOS], [2, 9, 8, 6, 1, EOS], [5, 5, EOS]]
    kinds = ["sentence", "replay", "sentence"]
    width = max(map(len, bodies)) + 2
    ids = torch.full((3, width), EOS)
    mask = torch.zeros((3, width), dtype=torch.long)
    for r, body in enumerate(bodies):
        span = slice(width - len(body), width) if left else slice(0, len(body))
        ids[r, span] = torch.tensor(body)
        mask[r, span] = 1
    labels = torch.where(mask.bool(), ids, torch.full_like(ids, IGNORE_INDEX))
    return ids, mask, labels, {row_key(b): k for b, k in zip(bodies, kinds, strict=True)}


@pytest.mark.parametrize("left", [False, True])
def test_targets_are_the_last_attended_eos_of_sentence_rows(left):
    ids, mask, labels, kinds = _batch(left)
    cut = terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)
    width = ids.size(1)
    assert cut["rows"] == [0, 2]
    assert cut["positions"] == ([width - 1, width - 1] if left else [3, 2])
    assert cut["kinds"] == ["sentence", "replay", "sentence"]
    assert cut["kept"] == 1


def test_removal_keeps_the_denominator_and_every_other_gradient():
    torch.manual_seed(0)
    ids, mask, labels, kinds = _batch()
    logits = torch.randn(ids.size(0), ids.size(1), VOCAB, requires_grad=True)
    shifted = labels[..., 1:]
    supervised = shifted != IGNORE_INDEX
    n = supervised.sum()
    per_token = _token_ce(logits[..., :-1, :], shifted)
    original = (per_token * supervised).sum() / n
    cut = terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)
    removed, per_target = removed_term(logits, labels, cut["rows"], cut["positions"], _token_ce)
    repaired = original - removed

    targeted = torch.zeros_like(supervised)
    for r, p in zip(cut["rows"], cut["positions"], strict=True):
        targeted[r, p - 1] = True
    expected = (per_token * (supervised & ~targeted)).sum() / n
    torch.testing.assert_close(repaired, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(per_target, per_token[targeted], rtol=0, atol=0)
    torch.testing.assert_close(original - repaired, per_token[targeted].sum() / n, rtol=1e-6, atol=1e-7)

    (grad_repaired,) = torch.autograd.grad(repaired, logits, retain_graph=True)
    (grad_original,) = torch.autograd.grad(original, logits, retain_graph=True)
    for r, p in zip(cut["rows"], cut["positions"], strict=True):
        assert torch.count_nonzero(grad_repaired[r, p - 1]) == 0
    keep = torch.ones(logits.shape[:2], dtype=torch.bool)
    keep[cut["rows"], [p - 1 for p in cut["positions"]]] = False
    torch.testing.assert_close(grad_repaired[keep], grad_original[keep], rtol=0, atol=0)

    # The trap the original denominator avoids: an ignore-index mean scales every kept term by n / (n - |E|).
    naive = (per_token * (supervised & ~targeted)).sum() / (supervised & ~targeted).sum()
    assert not torch.allclose(naive, repaired)


@pytest.mark.parametrize("weight", [0.0, 0.1, 0.3, 1.0])
def test_a_terminal_weight_scales_only_the_terminal_gradients(weight):
    """pk.eosrepair's loss, original - (1 - weight) * removed, against the weighted sum over the original count."""
    torch.manual_seed(1)
    ids, mask, labels, kinds = _batch()
    logits = torch.randn(ids.size(0), ids.size(1), VOCAB, dtype=torch.float64, requires_grad=True)

    def token_ce(shift_logits, shift_labels):
        flat = cross_entropy(shift_logits.reshape(-1, VOCAB), shift_labels.reshape(-1), ignore_index=IGNORE_INDEX,
                             reduction="none")
        return flat.reshape(shift_labels.shape)

    shifted = labels[..., 1:]
    supervised = shifted != IGNORE_INDEX
    per_token = token_ce(logits[..., :-1, :], shifted)
    original = (per_token * supervised).sum() / supervised.sum()
    cut = terminal_targets(ids, mask, labels, kinds, ("sentence", "replay"), EOS)
    prev = [p - 1 for p in cut["positions"]]
    coefficient = supervised.double()
    coefficient[cut["rows"], prev] = weight
    per_target = token_ce(logits[cut["rows"], prev][None], labels[cut["rows"], cut["positions"]][None])[0]
    removed, _ = removed_term(logits, labels, cut["rows"], cut["positions"], token_ce)
    torch.testing.assert_close(removed, (per_target.sum() / supervised.sum()).float(), rtol=1e-6, atol=0)
    weighted = original - (1.0 - weight) * removed
    torch.testing.assert_close(weighted, (per_token * coefficient).sum() / supervised.sum(), rtol=1e-6, atol=0)
    (got,) = torch.autograd.grad(weighted, logits, retain_graph=True)
    (full,) = torch.autograd.grad(original, logits)
    torch.testing.assert_close(got[cut["rows"], prev], weight * full[cut["rows"], prev], rtol=0, atol=1e-7)
    keep = torch.ones(logits.shape[:2], dtype=torch.bool)
    keep[cut["rows"], prev] = False
    torch.testing.assert_close(got[keep], full[keep], rtol=0, atol=0)


def test_no_target_rows_removes_nothing():
    ids, mask, labels, kinds = _batch()
    kinds = dict.fromkeys(kinds, "replay")
    cut = terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)
    removed, per_target = removed_term(torch.randn(3, ids.size(1), VOCAB), labels, cut["rows"], cut["positions"],
                                       _token_ce)
    assert cut["rows"] == [] and float(removed) == 0.0 and per_target.numel() == 0
    assert cut["kept"] == 3


def test_refuses_a_row_missing_from_the_map():
    ids, mask, labels, kinds = _batch()
    kinds.pop(next(iter(kinds)))
    with pytest.raises(RuntimeError, match="provenance map"):
        terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)


def test_refuses_labels_on_padding():
    ids, mask, labels, kinds = _batch()
    labels[0, -1] = EOS  # the collator labelling a pad EOS
    with pytest.raises(RuntimeError, match="outside their attention mask"):
        terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)


def test_refuses_a_sentence_row_whose_eos_is_unsupervised():
    ids, mask, labels, kinds = _batch()
    labels[0, 3] = IGNORE_INDEX
    with pytest.raises(RuntimeError, match="not a supervised EOS"):
        terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)


def test_refuses_a_split_mask():
    ids, mask, labels, kinds = _batch()
    mask[1, 2] = 0
    labels[1, 2] = IGNORE_INDEX
    with pytest.raises(RuntimeError, match="contiguous"):
        terminal_targets(ids, mask, labels, kinds, ("sentence",), EOS)


def test_every_kind_targets_every_row_end():
    ids, mask, labels, kinds = _batch()
    cut = terminal_targets(ids, mask, labels, kinds, ("sentence", "paragraph", "replay"), EOS)
    assert cut["rows"] == [0, 1, 2]
    assert cut["positions"] == [3, 5, 2]
    assert cut["kept"] == 0
