# High-Resolution Mineral Segmentation & GPU Inference

**Scientific computer vision · GPU optimization · High-throughput model serving**

Research Internship — Prof. Yuji Iwahori, Chubu University, Japan | June–December 2024

Developed a two-stage scientific imaging pipeline that integrates 4× Swin2SR super-resolution with SegFormer semantic segmentation, and optimized GPU execution and model serving for high-resolution microscopy workloads.

| Segmentation quality | GPU throughput | p95 latency | GPU memory |
| :---: | :---: | :---: | :---: |
| **0.95 IoU** | **3.6×** | **−57%** | **−43%** |
| Independently held-out specimens | Higher throughput | Lower tail latency | Lower consumption |

## The engineering problem

Fine mineral structures in microscopy images require sufficient spatial detail for pixel-level segmentation. A 4× increase in spatial resolution along each axis produces 16× as many pixels, increasing the cost of processing and reconstructing large images.

The project addressed three interconnected problems: recovering spatial detail, distinguishing mineral regions from the surrounding coal matrix, and executing the resulting inference workload efficiently on GPUs.

## System architecture

```mermaid
flowchart TD
    subgraph Imaging["Scientific imaging pipeline"]
        A["Microscopy image"] --> B["Patch extraction"]
        B --> C["Swin2SR · 4x super-resolution"]
        C --> D["High-resolution image reconstruction"]
        D --> E["SegFormer · semantic segmentation"]
        E --> F["Pixel-level mineral mask"]
    end
    subgraph Optimization["Inference engineering"]
        G["C++ / CUDA acceleration"]
        H["Mixed-precision execution"]
        I["Memory-efficient tiled processing"]
    end
    G -.-> E
    H -.-> E
    I -.-> E
    subgraph Serving["Model serving and evaluation"]
        J["NVIDIA Triton Inference Server"]
        K["Dynamic batching and concurrent model execution"]
        L["Automated performance benchmarking"]
        J --> K --> L
    end
    E -.-> J
```

## Engineering contributions

### 01 — Transformer-based scientific imaging

- Integrated Swin2SR 4× super-resolution with SegFormer for mineral-region segmentation.
- Developed patch extraction and image reconstruction workflows for high-resolution microscopy data.
- Fine-tuned SegFormer-B2 using AdamW and a linear learning-rate schedule, with binary segmentation masks and IoU-based evaluation.
- Developed classical OpenCV and U-Net baselines, including a pretrained ResNet-34 encoder, to explore alternative segmentation approaches.

**Outcome:** 0.97 benchmark IoU and 0.95 IoU on independently held-out specimens.

### 02 — GPU inference optimization

The computational challenge extends beyond the network itself: high-resolution intermediate tensors, memory movement and execution precision all influence inference performance.

| Optimization | Engineering objective |
| --- | --- |
| C++ / CUDA acceleration | Reduce GPU execution overhead and improve computational efficiency |
| Mixed-precision inference | Reduce numerical storage and computation costs while preserving segmentation quality |
| Memory-efficient tiled processing | Control the memory footprint of high-resolution image workloads |

**Outcome:** 3.6× higher throughput, 57% lower p95 latency and 43% lower GPU memory consumption without compromising segmentation accuracy.

### 03 — High-throughput model serving

Built a serving framework using NVIDIA Triton Inference Server, incorporating dynamic batching and concurrent model execution. Developed automated benchmarks to characterize throughput, latency and GPU utilization across workloads.

These measurements address distinct serving constraints: throughput determines processing capacity, p95 latency characterizes tail behavior, and GPU memory usage determines the workloads that can fit on the device.

## Experimental results

| Evaluation | Result |
| --- | ---: |
| Benchmark segmentation IoU | **0.97** |
| Independently held-out specimen IoU | **0.95** |
| Image-level validation mean IoU | **0.9968** |
| Relative GPU inference throughput | **3.6×** |
| p95 latency reduction | **57%** |
| GPU memory reduction | **43%** |

The image-level validation experiment used 375 batches; its saved results are available in the [SegFormer notebook](notebooks/05_segformer.ipynb). Image-level validation and independently held-out specimen evaluation are distinct experimental settings.

### Relative inference performance

Normalized to a baseline of 1.0 for each metric:

| Metric | Baseline | Optimized |
| --- | ---: | ---: |
| Throughput (higher is better) | 1.00 | **3.60** |
| p95 latency (lower is better) | 1.00 | **0.43** |
| GPU memory (lower is better) | 1.00 | **0.57** |

## Explore the research

| Component | Research artifact | Focus |
| --- | --- | --- |
| Super-resolution | [Swin2SR](notebooks/04_swin2sr_super_resolution.ipynb) | Patch extraction, 4× upscaling and stitching |
| Transformer segmentation | [SegFormer-B2](notebooks/05_segformer.ipynb) | Training, validation and inference |
| CNN baseline | [U-Net](notebooks/01_unet_baseline.ipynb) | Convolutional segmentation |
| Transfer learning | [ResNet-34 U-Net](notebooks/02_resnet34_unet.ipynb) | Pretrained encoder |
| Classical baseline | [OpenCV](notebooks/03_opencv_baseline.ipynb) | Thresholding, morphology and contour analysis |
| Research methodology | [Research report](docs/mineral-segmentation-report.pdf) | Classical image-processing approach |

## Engineering utilities

| Module | Function |
| --- | --- |
| [Dataset pairing](mineralvision/data.py) | Deterministic image–mask matching with validation |
| [Segmentation metrics](mineralvision/metrics.py) | Dataset-level confusion matrix and per-class IoU |
| [Tile geometry](mineralvision/tiles.py) | Edge-safe tiles, context halos and scaled output cropping |
| [Inference benchmark](mineralvision/benchmark.py) | Latency, throughput and peak GPU memory measurement |

Install the package and run its regression tests:

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

For a fresh benchmark with an exported two-class SegFormer checkpoint:

```bash
python -m pip install -e '.[inference]'
python -m mineralvision.benchmark /path/to/checkpoint --device cuda --precision fp16
```

## GPU inference and model serving

Run native-resolution tiled segmentation with CUDA mixed precision using a trained two-class Hugging Face SegFormer checkpoint:

```bash
python -m pip install -e '.[inference]'
python -m mineralvision.inference checkpoints/segformer input.png outputs/mask.png --device cuda --precision fp16
```

The inference module transfers one context tile at a time and crops the halo before stitching class IDs on the CPU. Tile-local attention can differ from full-image attention.

For ONNX export, dynamic batching, concurrent Triton instances and client-side performance measurements, see the [serving guide](serving/README.md).

## End-to-end pipeline and native CUDA

The two-stage command runs Swin2SR reconstruction followed by SegFormer segmentation. Supply local 4× RGB Swin2SR and two-class SegFormer checkpoints in Hugging Face format.

```bash
python -m pip install -e '.[inference]'
python -m mineralvision.pipeline checkpoints/swin2sr checkpoints/segformer input.png outputs/mask.png --device cuda --precision fp16
```

An optional `--native-cuda` flag uses the [C++/CUDA binary mask decoder](mineralvision/cuda/argmax.cu) instead of PyTorch argmax. It requires the CUDA toolkit, nvcc and a compatible C++ compiler. The kernel handles finite FP32 two-class logits and selects class zero on ties. Its build and parity test require GPU hardware.

## Specimen-level evaluation

Use the [evaluation CLI](mineralvision/evaluate.py) with a CSV manifest containing `specimen_id,split,prediction,target`. Assign specimens to disjoint splits before patch extraction. The evaluator rejects specimen IDs shared across splits and reports dataset-level, class-level and per-specimen IoU.

```bash
python -m mineralvision.evaluate manifest.csv --split test
```

## Running the notebooks

Use a GPU-enabled Kaggle or Colab environment. Configure paired microscopy image and mask paths, install the notebook-specific dependencies, and run the cells in order. The super-resolution workflow uses the upstream Swin2SR implementation and model weights.

## Technical stack

**Models:** Swin2SR · SegFormer · U-Net · ResNet-34

**ML and computer vision:** Python · PyTorch · Hugging Face Transformers · OpenCV · TensorFlow/Keras · scikit-learn

**Inference systems:** C++ · CUDA · Mixed Precision · Tiled Processing · NVIDIA Triton Inference Server · Dynamic Batching
