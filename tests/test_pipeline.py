from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
from mineralvision.pipeline import super_resolve
from mineralvision.kernels import binary_argmax


class Nearest4x(torch.nn.Module):
    def forward(self, pixel_values):
        return SimpleNamespace(reconstruction=pixel_values.repeat_interleave(4, -2).repeat_interleave(4, -1))


def test_sr_odd_edges_and_halo():
    x = torch.rand(3, 19, 27, generator=torch.Generator().manual_seed(42))
    expected = x.repeat_interleave(4, -2).repeat_interleave(4, -1)
    assert torch.equal(super_resolve(Nearest4x(), x, tile_size=11, halo=3), expected)


def test_binary_argmax_ties():
    x = torch.tensor([[[1., 0., -1.]], [[1., 2., -2.]]])
    assert binary_argmax(x).tolist() == [[0, 1, 0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_native_kernel_parity():
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip("CUDA toolkit required")
    x = torch.randn(2, 35, 71, device="cuda")
    x[:, 0, 0] = 1
    assert torch.equal(binary_argmax(x, native=True), binary_argmax(x))
