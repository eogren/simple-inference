"""Thin Python wrappers over the compiled CUDA extension.

This is the boundary between Python and the kernels. Right now it exposes only
the hello-world ``add_one`` connectivity check; as Stages 1-4 land, add the real
ops here (e.g. ``apply_temperature``, ``top_k``, ``top_p_mask``, ``sample``) and
wire them into :func:`sampler.sampler.sample`'s ``backend="cuda"`` path.
"""

import torch

from ._ext import get_ext


def add_one(x: torch.Tensor) -> torch.Tensor:
    """Hello-world connectivity check: returns ``x + 1`` computed on the GPU.

    Not part of real sampling — proves the build/load/call path works.
    """
    return get_ext().add_one(x)
