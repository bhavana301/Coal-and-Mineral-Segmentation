#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

__global__ void binary_argmax_kernel(const float* logits, uint8_t* mask,
                                     int64_t pixels) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < pixels) {
        // Match torch.argmax: ties select the first class.
        mask[i] = static_cast<uint8_t>(logits[pixels + i] > logits[i]);
    }
}

torch::Tensor binary_argmax_cuda(torch::Tensor logits) {
    TORCH_CHECK(logits.is_cuda(), "Expected CUDA tensor");
    TORCH_CHECK(logits.scalar_type() == at::kFloat, "Expected float32");
    TORCH_CHECK(logits.is_contiguous(), "Expected contiguous tensor");
    TORCH_CHECK(logits.dim() == 3 && logits.size(0) == 2, "Expected [2,H,W]");
    const c10::cuda::CUDAGuard guard(logits.device());
    const int64_t pixels = logits.size(1) * logits.size(2);
    auto mask = torch::empty({logits.size(1), logits.size(2)},
                             logits.options().dtype(torch::kUInt8));
    if (pixels == 0) return mask;
    constexpr int threads = 256;
    const int64_t blocks = (pixels + threads - 1) / threads;
    TORCH_CHECK(blocks <= 2147483647LL, "Grid exceeds CUDA limit");
    binary_argmax_kernel<<<static_cast<unsigned int>(blocks), threads, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), mask.data_ptr<uint8_t>(), pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return mask;
}
