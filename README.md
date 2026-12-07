# Scientific Image Segmentation & GPU Inference

Research with Prof. Yuji Iwahori, Chubu University, Japan · June–December 2024

High-resolution semantic segmentation of coal and mineral regions in microscopy imagery. The research combines 4× Swin2SR super-resolution with SegFormer, comparing learned segmentation with classical image processing and convolutional baselines.

## Research scope

The original research included two-stage super-resolution and segmentation, GPU inference optimization (C++/CUDA, mixed precision and memory-efficient tiling), and NVIDIA Triton serving with dynamic batching and concurrent execution.

This repository preserves the available research notebooks. The original optimized GPU implementation, Triton configurations, trained checkpoints and specimen-level evaluation records are not currently included.

## Architecture

```mermaid
flowchart LR
    A[Microscope image] --> B[Patch extraction]
    B --> C[Swin2SR 4x]
    C --> D[Stitch high-resolution image]
    D --> E[SegFormer B2]
    E --> F[Resize logits and predict mask]
    A --> G[OpenCV and U-Net baselines]
    F --> H[Segmentation evaluation]
    G --> H
```

The diagram describes the notebook stages, not a packaged end-to-end serving implementation. The segmentation notebook resizes inputs to 360 × 640; the archived code does not demonstrate native-resolution segmentation throughout.

## Results and evidence

| Evaluation | Result | Evidence |
| --- | ---: | --- |
| Research benchmark IoU | 0.97 | Historical research result; reported on resume |
| Independently held-out specimen IoU | 0.95 | Historical research result; reported on resume |
| GPU inference throughput improvement | 3.6× | Historical research result; reported on resume |
| GPU p95 latency reduction | 57% | Historical research result; reported on resume |
| GPU memory reduction | 43% | Historical research result; reported on resume |
| Archived notebook validation mean IoU | 0.9968 | Saved notebook output; random image-level split, mean of 375 batch IoUs |

The notebook's 0.9968 score is not evidence of independent specimen generalization. The historical metrics above have not been independently reproduced from the files currently available here. The original dataset, checkpoint and hardware/run logs needed to reproduce them are not included.

## Repository guide

| Artifact | Purpose |
| --- | --- |
| [Swin2SR preprocessing](swin2sr_resolution_savebmp.ipynb) | Grayscale patch extraction, 4× super-resolution, stitching |
| [SegFormer training and evaluation](segformer_code_withresults.ipynb) | Pretrained B2 model, image/mask loading, AdamW training, validation output |
| [U-Net](coal_segmentation_unet.ipynb) | Convolutional segmentation baseline |
| [ResNet-34 U-Net](coalsegmentationbackboneresnet34%20(4).ipynb) | Pretrained encoder baseline |
| [OpenCV baseline](mineral_segementation%20(1).ipynb) | Thresholding, morphology and contour-based segmentation |
| [Classical-method report](Report%20(2)%20(2).pdf) | Archived research report |

## Reproduction notes

The notebooks were originally developed for Kaggle/Colab GPU environments. They are research archives, not a turnkey installation. To rerun them, supply appropriately licensed paired microscopy images and masks, configure notebook paths, and install compatible versions of PyTorch, torchvision, Transformers, OpenCV, scikit-learn and the notebook-specific dependencies. The Swin2SR notebook also requires its upstream implementation and model weights.

Before using the archived notebooks for a new experiment:

- Split by original specimen before extracting patches; check for overlap and duplicate images across splits.
- Initialize an actual two-class SegFormer decoder/head rather than only changing its configuration; verify logits and label dimensions.
- Ensure inference reads RGB microscopy images, not target masks; preserve nearest-neighbor interpolation for discrete masks.
- Use global per-class confusion counts to calculate dataset-level IoU; report class-wise scores and absent-class policy.
- Evaluate tile boundary artifacts, padding and mask alignment against a whole-image reference where feasible.

## Performance evaluation protocol

For a reproducible follow-up, compare the same model weights and input geometry under FP32, mixed precision and tiled inference. Verify accuracy before interpreting speedups. Record GPU model, software versions, batch sizes, warm-up, sample count and timing scope. Synchronize GPU measurements and report throughput, p50/p95 latency and peak GPU memory. For Triton, measure client-side latency and server throughput under controlled concurrency and document the batching configuration.

This is a proposed reproduction protocol, not a claim that a new GPU benchmark or Triton deployment has been executed in this repository.

## Technology

PyTorch · Hugging Face Transformers · Swin2SR · SegFormer · OpenCV · TensorFlow/Keras · scikit-learn

Historical research systems: C++/CUDA · mixed precision · NVIDIA Triton Inference Server.
