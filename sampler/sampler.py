"""Token sampling: parameters, a torch reference implementation, and the seam
where the CUDA kernel pipeline (Stages 1-4, see CUDA_SAMPLING.md) will take over.

The reference implementation is plain torch and is the source of truth for
*correctness*: as each CUDA stage lands, test the kernel against this. Today the
engine calls :func:`sample`, which dispatches to the reference path.
"""

from dataclasses import dataclass
from typing import Literal

import torch

Backend = Literal["torch", "cuda"]


@dataclass(frozen=True)
class SamplingParams:
    """Knobs for a single generation request.

    Disabled/identity values (the defaults) make sampling equivalent to
    standard multinomial sampling at temperature 1.0.
    """

    temperature: float = 1.0
    top_k: int = 0  # 0 disables top-k
    top_p: float = 1.0  # 1.0 disables top-p (nucleus)
    seed: int | None = None  # None -> nondeterministic

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")


def sample(
    logits: torch.Tensor,
    params: SamplingParams,
    *,
    backend: Backend = "torch",
) -> int:
    """Pick the next token id from a 1-D ``logits`` tensor (shape ``[vocab]``).

    ``backend="cuda"`` is the integration seam for the kernel work; until the
    stages land it raises, so the engine stays on the validated torch path.
    """
    if logits.dim() != 1:
        raise ValueError(f"expected 1-D logits, got shape {tuple(logits.shape)}")

    if backend == "cuda":
        # TODO(Stages 1-4): route through sampler.kernels once the CUDA
        # temperature -> top-k -> top-p -> sample pipeline is implemented.
        raise NotImplementedError(
            "CUDA sampling backend not implemented yet — see CUDA_SAMPLING.md"
        )

    return _sample_reference(logits, params)


def _sample_reference(logits: torch.Tensor, params: SamplingParams) -> int:
    """Pure-torch reference sampler. Correctness source of truth."""
    logits = logits.float()

    # Greedy shortcut: temperature 0 means "always the argmax".
    if params.temperature == 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / params.temperature

    # top-k: keep only the k largest logits.
    if params.top_k > 0:
        k = min(params.top_k, logits.numel())
        kth_value = torch.topk(logits, k).values[-1]
        logits = torch.where(
            logits < kth_value, logits.new_full((), float("-inf")), logits
        )

    # top-p (nucleus): keep the smallest set of tokens whose cumulative
    # probability mass reaches top_p (always keeping at least the top token).
    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Drop everything strictly past the threshold, shifted so the token
        # that crosses the threshold is retained.
        remove = cum_probs > params.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits[sorted_idx[remove]] = float("-inf")

    probs = torch.softmax(logits, dim=-1)

    generator = None
    if params.seed is not None:
        generator = torch.Generator(device=probs.device).manual_seed(params.seed)

    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())
