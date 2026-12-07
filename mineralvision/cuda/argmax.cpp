#include <torch/extension.h>

torch::Tensor binary_argmax_cuda(torch::Tensor logits);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("binary_argmax", &binary_argmax_cuda,
          "Binary class IDs from contiguous CUDA float32 logits");
}
