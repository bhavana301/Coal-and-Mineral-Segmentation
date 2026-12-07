"""Native-resolution SegFormer inference with bounded device-side tile memory."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mineralvision.tiles import tiles


def load_model(checkpoint, device):
    from transformers import SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation.from_pretrained(
        checkpoint, local_files_only=True
    ).eval().to(device)
    if model.config.num_labels != 2:
        raise ValueError("Expected a two-class SegFormer checkpoint")
    return model


def preprocess(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std


@torch.inference_mode()
def predict_tiled(model, image, device="cpu", precision="fp32", tile_size=512, halo=64, native_cuda=False):
    """Return CPU class IDs; only one context tile is transferred to the device.

    Tile-local attention can differ from whole-image attention.
    """
    device = torch.device(device)
    if precision not in {"fp32", "fp16"}:
        raise ValueError("Unsupported precision")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Expected CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 requires CUDA")
    if image.ndim != 3 or image.shape[0] != 3 or image.device.type != "cpu":
        raise ValueError("Expected normalized CPU tensor [3,H,W]")
    h, w = image.shape[-2:]
    mask = torch.empty((h, w), dtype=torch.uint8)
    model.eval()
    for tile in tiles(w, h, tile_size, halo):
        x0, y0, x1, y1 = tile.core
        cx0, cy0, cx1, cy1 = tile.context
        patch = image[:, cy0:cy1, cx0:cx1].unsqueeze(0).to(device)
        ph, pw = patch.shape[-2:]
        # SegFormer spatial-reduction attention needs sufficient spatial extent.
        patch = F.pad(patch, (0, max(0, 32-pw), 0, max(0, 32-ph)), mode="replicate")
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=precision == "fp16"):
            logits = model(pixel_values=patch).logits
        if logits.shape[1] != 2:
            raise ValueError("Expected two output channels")
        logits = F.interpolate(logits.float(), size=patch.shape[-2:],
                               mode="bilinear", align_corners=False)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite segmentation logits")
        sy, sx = tile.crop_slices()
        from mineralvision.kernels import binary_argmax
        mask[y0:y1, x0:x1] = binary_argmax(logits[0, :, sy, sx], native_cuda).cpu()
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--halo", type=int, default=64)
    p.add_argument("--native-cuda", action="store_true")
    args = p.parse_args()
    model = load_model(args.checkpoint, args.device)
    with Image.open(args.image) as im:
        x = preprocess(im)
    mask = predict_tiled(model, x, args.device, args.precision, args.tile_size, args.halo, native_cuda=args.native_cuda)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.numpy() * 255).save(args.output)


if __name__ == "__main__":
    main()
