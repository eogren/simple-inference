"""Custom token sampling for the inference engine.

Public API:
    SamplingParams  — per-request sampling knobs
    sample()        — pick the next token id from logits (torch reference today)
    kernels         — thin wrappers over the compiled CUDA extension
"""

from .sampler import Backend, SamplingParams, sample

__all__ = ["Backend", "SamplingParams", "sample"]
