"""Measure model forward-pass performance with synthetic inputs."""
import argparse
import json
import time

import numpy as np


def main():
    import torch
    from transformers import SegformerForSemanticSegmentation

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", help="Local Hugging Face SegFormer checkpoint directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=50)
    a = p.parse_args()
    if min(a.batch, a.height, a.width, a.steps) < 1 or a.warmup < 0:
        p.error("Invalid benchmark dimensions or iteration count")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if a.precision == "fp16" and a.device != "cuda":
        p.error("fp16 requires CUDA")
    device = torch.device(a.device)
    torch.manual_seed(42)
    model = SegformerForSemanticSegmentation.from_pretrained(
        a.checkpoint, local_files_only=True
    ).eval().to(device)
    if model.config.num_labels != 2:
        p.error("A two-class segmentation checkpoint is required")
    x = torch.randn(a.batch, 3, a.height, a.width, device=device)

    def sync():
        if a.device == "cuda":
            torch.cuda.synchronize(device)

    def forward():
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=a.precision == "fp16"):
            return model(pixel_values=x).logits

    durations = []
    with torch.inference_mode():
        for _ in range(a.warmup):
            forward()
        sync()
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(a.steps):
            sync()
            start = time.perf_counter()
            output = forward()
            sync()
            durations.append(time.perf_counter() - start)
        if output.shape[1] != 2 or not torch.isfinite(output).all().item():
            raise RuntimeError("Invalid model output")
    d = np.asarray(durations)
    print(json.dumps({
        "workload": "synthetic model forward pass",
        "device": torch.cuda.get_device_name(device) if a.device == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "precision": a.precision, "batch": a.batch,
        "height": a.height, "width": a.width,
        "warmup": a.warmup, "steps": a.steps,
        "p50_ms": float(np.percentile(d, 50)*1000),
        "p95_ms": float(np.percentile(d, 95)*1000),
        "images_per_second": float(a.batch/d.mean()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if a.device == "cuda" else None
    }, indent=2))


if __name__ == "__main__":
    main()
