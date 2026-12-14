import numpy as np
import torch

from guardian_of_truth.uncertainty import compute_uncertainty_scalars


def test_uncertainty_vector_has_expected_shape_and_is_finite():
    torch.manual_seed(7)
    sequence, vocabulary = 8, 11
    logits = torch.randn(1, sequence, vocabulary)
    input_ids = torch.randint(0, vocabulary, (1, sequence))
    result = compute_uncertainty_scalars(logits, input_ids, answer_start=3)
    assert result is not None
    assert result.shape == (18,)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result[16] == 5


def test_single_answer_token_returns_none():
    logits = torch.zeros(1, 4, 5)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    assert compute_uncertainty_scalars(logits, input_ids, answer_start=3) is None
