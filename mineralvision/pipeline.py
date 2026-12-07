"""Two-stage Swin2SR 4x reconstruction and tiled SegFormer inference."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mineralvision.inference import load_model, predict_tiled, preprocess
from mineralvision.tiles import tiles


@torch.inference_mode()
def super_resolve(model, image, device="cpu", tile_size=128, halo=32, window=8):
    """Reconstruct 4x RGB on CPU while keeping device inputs tile-sized."""
    if image.ndim != 3 or image.shape[0] != 3 or image.device.type != "cpu":
        raise ValueError("Expected CPU RGB tensor [3,H,W]")
    if not isinstance(window, int) or window < 1:
        raise ValueError("Invalid window size")
    h, w = image.shape[-2:]
    output = torch.empty((3, h*4, w*4), dtype=torch.float32)
    model.eval()
    for tile in tiles(w, h, tile_size, halo):
        x0, y0, x1, y1 = tile.core
        cx0, cy0, cx1, cy1 = tile.context
        patch = image[:, cy0:cy1, cx0:cx1].unsqueeze(0).to(device)
        ph, pw = patch.shape[-2:]
        patch = F.pad(patch, (0, (-pw) % window, 0, (-ph) % window), mode="replicate")
        result = model(pixel_values=patch).reconstruction
        if tuple(result.shape) != (1, 3, patch.shape[-2]*4, patch.shape[-1]*4):
            raise ValueError("Expected an RGB 4x super-resolution model")
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Non-finite reconstruction")
        sy, sx = tile.crop_slices(4)
        output[:, y0*4:y1*4, x0*4:x1*4] = result[0, :, sy, sx].float().cpu()
    return output.clamp_(0, 1)


def main():
    from transformers import Swin2SRForImageSuperResolution

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sr_checkpoint")
    p.add_argument("seg_checkpoint")
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--sr-tile", type=int, default=128)
    p.add_argument("--sr-halo", type=int, default=32)
    p.add_argument("--seg-tile", type=int, default=512)
    p.add_argument("--seg-halo", type=int, default=64)
    p.add_argument("--native-cuda", action="store_true")
    a = p.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if a.device == "cpu" and (a.precision == "fp16" or a.native_cuda):
        p.error("FP16 and native CUDA require a GPU")
    sr = Swin2SRForImageSuperResolution.from_pretrained(
        a.sr_checkpoint, local_files_only=True
    ).eval().to(a.device)
    with Image.open(a.image) as im:
        x = torch.from_numpy(np.array(im.convert("RGB"), dtype=np.float32)/255)
        x = x.permute(2, 0, 1).contiguous()
    high = super_resolve(sr, x, a.device, a.sr_tile, a.sr_halo,
                         int(sr.config.window_size))
    del sr
    rgb = (high.permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
    del high
    seg = load_model(a.seg_checkpoint, a.device)
    mask = predict_tiled(seg, preprocess(Image.fromarray(rgb)), a.device,
                         a.precision, a.seg_tile, a.seg_halo, native_cuda=a.native_cuda)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.numpy()*255).save(a.output)


if __name__ == "__main__":
    main()
