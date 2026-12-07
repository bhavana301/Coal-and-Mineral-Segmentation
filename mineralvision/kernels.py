"""Optional native CUDA binary mask decoding.

Build on first use with PyTorch's extension loader; requires nvcc and a
compatible host compiler. Inputs must be finite.
"""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    root = Path(__file__).parent / "cuda"
    return load(
        name="mineralvision_binary_argmax",
        sources=[str(root / "argmax.cpp"), str(root / "argmax.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def binary_argmax(logits, native=False):
    """Decode finite [2,H,W] float32 logits, selecting class zero on ties."""
    if logits.ndim != 3 or logits.shape[0] != 2:
        raise ValueError("Expected logits [2,H,W]")
    if not native:
        return logits.argmax(dim=0).to(torch.uint8)
    if not logits.is_cuda:
        raise ValueError("Native kernel requires CUDA")
    return _extension().binary_argmax(logits.float().contiguous())
