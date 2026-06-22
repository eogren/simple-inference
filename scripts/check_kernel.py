#!/usr/bin/env python
"""Standalone connectivity check for the CUDA sampler extension.

Run it after touching anything in sampler/csrc or the build wiring:

    uv run python scripts/check_kernel.py

It compiles the extension (first run is slow), runs the hello-world kernel on
the GPU, and verifies the result — no server or model required.
"""

import sys

import torch

from sampler import SamplingParams, sample
from sampler.kernels import add_one


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available on this machine.")
        return 1

    device = torch.cuda.get_device_name(0)
    print(f"CUDA device: {device}")

    # 1. Kernel build/load/call path.
    x = torch.arange(8, dtype=torch.float32, device="cuda")
    y = add_one(x)
    if not torch.allclose(y, x + 1):
        print(f"FAIL: add_one returned {y.tolist()}, expected {(x + 1).tolist()}")
        return 1
    print(f"OK: add_one kernel -> {y.tolist()}")

    # 2. Sampler entry point on a real-sized logits vector.
    logits = torch.randn(151_936, device="cuda")  # ~Qwen2.5 vocab size
    token = sample(logits, SamplingParams(temperature=0.0))  # greedy
    if token != int(torch.argmax(logits).item()):
        print("FAIL: greedy sample did not return argmax")
        return 1
    print(f"OK: greedy sample -> token {token}")

    print("\nAll connectivity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
