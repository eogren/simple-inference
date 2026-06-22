"""Unit tests for the sampler.

The reference-sampler and params tests run anywhere (CPU). The kernel tests are
gated on a real GPU.

    uv run pytest tests/test_sampler.py
"""

import pytest
import torch

from sampler import SamplingParams, sample

cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


# --- SamplingParams validation ------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1},
        {"top_k": -1},
        {"top_p": 0.0},
        {"top_p": 1.5},
    ],
)
def test_invalid_params_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SamplingParams(**kwargs)


def test_default_params_are_valid() -> None:
    p = SamplingParams()
    assert p.temperature == 1.0
    assert p.top_k == 0
    assert p.top_p == 1.0
    assert p.seed is None


# --- reference sampler --------------------------------------------------------


def test_sample_rejects_non_1d_logits() -> None:
    with pytest.raises(ValueError):
        sample(torch.zeros(2, 4), SamplingParams())


def test_greedy_returns_argmax() -> None:
    logits = torch.tensor([0.1, 5.0, -2.0, 3.0])
    assert sample(logits, SamplingParams(temperature=0.0)) == 1


def test_seed_is_deterministic() -> None:
    logits = torch.randn(100)
    params = SamplingParams(temperature=1.0, seed=1234)
    first = sample(logits, params)
    assert all(sample(logits, params) == first for _ in range(5))


def test_top_k_one_is_greedy() -> None:
    logits = torch.tensor([0.1, 5.0, -2.0, 3.0])
    # With only the single best logit eligible, sampling must return it.
    assert sample(logits, SamplingParams(top_k=1, seed=0)) == 1


def test_top_k_restricts_support() -> None:
    logits = torch.tensor([10.0, 9.0, -100.0, -100.0])
    # Only the top 2 are eligible; the masked tokens must never be drawn.
    drawn = {sample(logits, SamplingParams(top_k=2, seed=s)) for s in range(50)}
    assert drawn <= {0, 1}


def test_top_p_restricts_support() -> None:
    # One token holds nearly all the probability mass; a tight nucleus must
    # collapse to it.
    logits = torch.tensor([20.0, 0.0, 0.0, 0.0])
    drawn = {sample(logits, SamplingParams(top_p=0.5, seed=s)) for s in range(50)}
    assert drawn == {0}


def test_cuda_backend_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        sample(torch.zeros(4), SamplingParams(), backend="cuda")


# --- CUDA kernel (GPU required) ----------------------------------------------


@cuda_only
def test_add_one_kernel() -> None:
    from sampler.kernels import add_one

    x = torch.arange(5, dtype=torch.float32, device="cuda")
    assert torch.allclose(add_one(x), x + 1)


@cuda_only
def test_reference_sampler_on_cuda() -> None:
    logits = torch.randn(1000, device="cuda")
    token = sample(logits, SamplingParams(temperature=0.0))
    assert token == int(torch.argmax(logits).item())
