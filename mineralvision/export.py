"""Export a batched ONNX model and verify CPU ONNX Runtime parity."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mineralvision.inference import load_model


class SegmentationLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        logits = self.model(pixel_values=pixel_values).logits
        return F.interpolate(logits, size=(360, 640), mode="bilinear", align_corners=False)


def export_model(model, output):
    import onnx
    import onnxruntime as ort

    wrapper = SegmentationLogits(model.cpu().eval()).eval()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(1, 3, 360, 640, generator=generator)
    with torch.no_grad():
        torch.onnx.export(wrapper, (x,), str(output), opset_version=17, dynamo=False,
                          input_names=["pixel_values"], output_names=["logits"],
                          dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(str(output))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for batch in (1, 2):
        x = torch.randn(batch, 3, 360, 640, generator=generator)
        with torch.no_grad():
            expected = wrapper(x).numpy()
        actual, = session.run(["logits"], {"pixel_values": x.numpy()})
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    print(f"ONNX parity checks passed for batch sizes 1 and 2: {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--output", default="serving/model_repository/segformer/1/model.onnx")
    args = p.parse_args()
    export_model(load_model(args.checkpoint, "cpu"), args.output)


if __name__ == "__main__":
    main()
