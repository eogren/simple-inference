// Hello-world CUDA kernel for the sampler extension.
//
// This file exists ONLY to prove the Python <-> CUDA build/load/call path
// works end to end on this machine. The kernel does something trivial and
// easy to verify (out[i] = in[i] + 1). It is NOT part of the real sampling
// pipeline — replace/extend it as you land Stages 1-4 (see CUDA_SAMPLING.md).

#include <torch/extension.h>

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void add_one_kernel(
    const float* __restrict__ in, float* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = in[idx] + 1.0f;
  }
}

// Adds 1.0 to every element of a float32 CUDA tensor. Purely a connectivity
// smoke test for the build/binding plumbing.
torch::Tensor add_one(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "add_one: input must be a CUDA tensor");
  TORCH_CHECK(
      x.scalar_type() == torch::kFloat32, "add_one: input must be float32");

  auto x_contig = x.contiguous();
  auto out = torch::empty_like(x_contig);
  const int n = static_cast<int>(x_contig.numel());

  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  add_one_kernel<<<blocks, threads>>>(
      x_contig.data_ptr<float>(), out.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "add_one",
      &add_one,
      "Add 1.0 to every element (hello-world connectivity kernel)");
}
