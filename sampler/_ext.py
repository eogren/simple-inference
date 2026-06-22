"""Build/load the CUDA sampler extension.

We use torch's JIT compiler (``torch.utils.cpp_extension.load``) rather than a
separate ``setup.py`` build step: it compiles on first import, caches the
result, and recompiles automatically when a source file changes — which is what
you want while iterating on a kernel. The compiled ``.so`` lands in torch's
extension cache (``~/.cache/torch_extensions/...``), not in the repo.

The extension is loaded lazily (on first ``get_ext()`` call) so that importing
this package never triggers a compile or requires a GPU — useful for tooling,
tests on CPU-only machines, and fast server startup when the kernel path is off.
"""

import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType

# nvcc lives here on this box but isn't on PATH; cpp_extension needs CUDA_HOME
# to find it. setdefault so an externally-set value still wins.
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

_CSRC = Path(__file__).parent / "csrc"
_SOURCES = [str(_CSRC / "hello_kernel.cu")]


@lru_cache(maxsize=1)
def get_ext() -> ModuleType:
    """Compile (first call) and return the loaded sampler extension module.

    Raises whatever torch raises on a build failure (missing nvcc, compile
    error, …). Cached, so the compile happens at most once per process.
    """
    from torch.utils.cpp_extension import load

    return load(
        name="sampler_kernels",
        sources=_SOURCES,
        verbose=True,
    )
