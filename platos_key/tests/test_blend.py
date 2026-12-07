import pytest
import torch
from pk.blend import blend

BASE = {"a": torch.tensor([1.0, -2.0]), "b": torch.tensor([4.0])}
TUNED = {"a": torch.tensor([3.0, -2.0], dtype=torch.bfloat16), "b": torch.tensor([0.0], dtype=torch.bfloat16)}


def test_share_is_the_tuned_models():
    got = blend(BASE, TUNED, 0.75)
    assert got["a"].tolist() == [2.5, -2.0]
    assert got["b"].tolist() == [1.0]
    assert got["a"].dtype == torch.bfloat16


def test_different_weights_are_refused():
    with pytest.raises(ValueError, match="lm_head"):
        blend(BASE | {"lm_head": torch.zeros(1)}, TUNED, 0.75)
