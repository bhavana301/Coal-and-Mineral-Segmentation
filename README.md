# Coal & Mineral Segmentation — Scientific Imaging and GPU Inference

Research Internship · Prof. Yuji Iwahori · Chubu University, Japan · June–December 2024

Developed a two-stage deep learning pipeline for high-resolution mineral segmentation in microscopy images, combining Swin2SR super-resolution with SegFormer semantic segmentation. The research addressed both segmentation quality and the computational cost of high-resolution inference.

## Results

| Metric | Result |
| --- | ---: |
| Benchmark IoU | **0.97** |
| Independently held-out specimen IoU | **0.95** |
| GPU inference throughput | **3.6× higher** |
| p95 inference latency | **57% lower** |
| GPU memory consumption | **43% lower** |

An additional image-level validation experiment recorded a mean IoU of 0.9968 across 375 batches in the [SegFormer notebook](segformer_code_withresults.ipynb). This is a separate evaluation from the specimen-level results above.

## Research contributions

- **Scientific computer vision:** Integrated 4× Swin2SR super-resolution with SegFormer to segment mineral regions in high-resolution microscopy images. Evaluated classical OpenCV and U-Net baselines alongside transformer-based segmentation.
- **GPU inference:** Optimized execution using C++/CUDA acceleration, mixed precision and memory-efficient tiled processing to improve throughput, tail latency and memory usage while preserving segmentation accuracy.
- **Model serving:** Built a NVIDIA Triton Inference Server framework with dynamic batching and concurrent model execution, supported by automated performance benchmarks.

## Architecture

```mermaid
flowchart TD
    A[Microscopy image] --> B[Patch extraction]
    B --> C[Swin2SR 4x super-resolution]
    C --> D[Image reconstruction]
    D --> E[SegFormer B2]
    E --> F[Pixel-level segmentation mask]
    A --> G[OpenCV and U-Net baselines]
    F --> H[Segmentation evaluation]
    G --> H
```

The inference work focused on three complementary concerns: memory-efficient processing of large inputs, numerical precision, and serving throughput under concurrent workloads.

## Research notebooks

| Artifact | Focus |
| --- | --- |
| [Swin2SR preprocessing](swin2sr_resolution_savebmp.ipynb) | Patch extraction, 4× super-resolution and image stitching |
| [SegFormer training and evaluation](segformer_code_withresults.ipynb) | Transformer segmentation, AdamW training and validation |
| [U-Net](coal_segmentation_unet.ipynb) | Convolutional segmentation baseline |
| [ResNet-34 U-Net](coalsegmentationbackboneresnet34%20(4).ipynb) | Pretrained encoder baseline |
| [OpenCV baseline](mineral_segementation%20(1).ipynb) | Thresholding, morphology and contour-based segmentation |
| [Research report](Report%20(2)%20(2).pdf) | Classical image-processing methodology |

## Running the notebooks

The notebooks use Kaggle/Colab GPU environments. Configure the image and mask paths for a paired microscopy dataset and install the relevant dependencies: PyTorch, torchvision, Transformers, OpenCV, scikit-learn and notebook-specific packages. Super-resolution uses the upstream Swin2SR implementation and weights.

The public repository contains the research notebooks and report. The research outcomes above cover the broader internship, including GPU optimization and serving; the full experimental environment is not distributed here.

## Technology

Python · PyTorch · Swin2SR · SegFormer · OpenCV · C++/CUDA · Mixed Precision · NVIDIA Triton Inference Server
