"""
Unit tests for the speculative decoding sampling/verification logic.
Run with: pytest tests/
"""

import torch
from app.server import _sample


def test_sample_greedy_is_argmax():
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
    token = _sample(logits, temperature=0.0)
    assert token.item() == 1  # index of max value


def test_sample_with_temperature_returns_valid_index():
    logits = torch.tensor([[1.0, 5.0, 2.0, 0.5]])
    token = _sample(logits, temperature=1.0)
    assert 0 <= token.item() < logits.shape[-1]


def test_sample_shape_is_preserved_for_batch():
    logits = torch.randn(2, 10)
    token = _sample(logits, temperature=0.0)
    assert token.shape == (2, 1)
