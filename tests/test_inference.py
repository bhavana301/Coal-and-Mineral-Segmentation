from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from mineralvision.inference import predict_tiled


class ToySegmentation(torch.nn.Module):
    def forward(self, pixel_values):
        x = pixel_values[:, :1]
        return SimpleNamespace(logits=torch.cat([-x, x], dim=1))


def test_tiled_pointwise_model():
    x = torch.randn(3, 71, 93, generator=torch.Generator().manual_seed(5))
    result = predict_tiled(ToySegmentation(), x, tile_size=29, halo=7)
    assert torch.equal(result, (x[0] > 0).to(torch.uint8))


def test_cpu_rejects_fp16():
    with pytest.raises(ValueError):
        predict_tiled(ToySegmentation(), torch.zeros(3, 64, 64), precision="fp16")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_fp16_path():
    x = torch.randn(3, 71, 93, generator=torch.Generator().manual_seed(5))
    model = ToySegmentation().cuda()
    result = predict_tiled(model, x, device="cuda", precision="fp16", tile_size=29, halo=7)
    assert torch.equal(result, (x[0] > 0).to(torch.uint8))
