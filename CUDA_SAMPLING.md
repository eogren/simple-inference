# CUDA Sampling — delivery tracking

Goal: replace `model.generate(do_sample=True)` with our own sampling pipeline,
implemented as a CUDA kernel, integrated into the FastAPI inference engine.

## Architecture / where things live

```
server/main.py        GenerateRequest carries temperature/top_k/top_p/seed,
                      builds SamplingParams, passes to engine.enqueue()
engine/engine.py      generate_one_token(): forward pass -> last-token logits
                      -> sampler.sample(logits, params)   <-- the integration seam
sampler/
  __init__.py         public API: SamplingParams, sample()
  sampler.py          SamplingParams + torch reference impl (correctness oracle)
                      sample(..., backend="cuda") is the stub the kernel fills in
  kernels.py          thin Python wrappers over the compiled extension
  _ext.py             JIT build/load via torch.utils.cpp_extension.load
  csrc/hello_kernel.cu  hello-world kernel (add_one) — REPLACE as stages land
scripts/check_kernel.py   standalone GPU connectivity smoke test
tests/test_sampler.py     unit tests (reference on CPU, kernels gated on GPU)
```

Data flow per token:
`logits [vocab]` → temperature → top-k → top-p → renormalize → sample → `token id`

The **torch reference implementation** in `sampler/sampler.py` does all of this
correctly today. It is the oracle: every CUDA stage should be tested for
equivalence against it (same logits + same seed → same token, or matching
distributions).

## Environment (verified)

- GPU: NVIDIA RTX PRO 500 Blackwell (`sm_120`, auto-detected by the JIT build)
- torch 2.12.0+cu130, nvcc 13.3 at `/usr/local/cuda` (set via `CUDA_HOME` in `_ext.py`)
- Build: JIT (`torch.utils.cpp_extension.load`) — recompiles on source change,
  caches under `~/.cache/torch_extensions/`. No `setup.py` step needed yet.

## Status

- [x] **Stage 0 — Scaffolding (done).** Hello-world `add_one` kernel compiles,
      loads, and runs on the GPU. Sampler module + torch reference + params
      plumbed through FastAPI → engine. Tests + smoke script green.
      Verify: `uv run python scripts/check_kernel.py` and
      `uv run pytest tests/test_sampler.py`.
- [ ] **Stage 1 — The Baseline.** CUDA kernel that applies temperature to an
      array of logits (`out[i] = logits[i] / T`). Add `apply_temperature` to
      `kernels.py`; test vs reference.
- [ ] **Stage 2 — The Heap.** Per-thread / per-warp block that finds the Top-K
      elements and discards the rest.
- [ ] **Stage 3 — The Scan.** Parallel prefix sum over the Top-K elements to
      compute the Top-P cumulative threshold.
- [ ] **Stage 4 — The Mask & Sample.** Mask tokens failing the Top-P cutoff,
      renormalize the survivors, and use an RNG to pick the final token.
      When this lands, flip `sample(..., backend="cuda")` from the
      `NotImplementedError` stub to the kernel path and switch the engine over.

## How to integrate each stage

1. Implement the kernel in `sampler/csrc/` (new `.cu` or extend existing;
   add the source to `_SOURCES` in `_ext.py`).
2. Expose it via a wrapper in `sampler/kernels.py`.
3. Add a unit test in `tests/test_sampler.py` asserting equivalence with the
   torch reference (use `@cuda_only`).
4. Once Stage 4 is done, route `sample(backend="cuda")` through the kernels and
   change the engine call in `generate_one_token` to use `backend="cuda"`.
