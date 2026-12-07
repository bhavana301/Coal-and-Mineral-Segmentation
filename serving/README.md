# SegFormer model serving

## Export

Use a trained two-class SegFormer checkpoint saved in Hugging Face format (configuration and weights).

```bash
python -m pip install -e '.[inference,serving]'
python -m mineralvision.export checkpoints/segformer
```

Export validates the ONNX graph and compares CPU ONNX Runtime logits to PyTorch at batch sizes 1 and 2. The input is FP32 ImageNet-normalized NCHW RGB with spatial dimensions 360 × 640. The output is FP32 two-class logits at input resolution. The batch axis is dynamic.

## Start Triton

Requirements: Linux host with an NVIDIA GPU, compatible NVIDIA driver and NVIDIA Container Toolkit. Choose an NVIDIA Triton server image compatible with the host driver.

```bash
export TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.03-py3
docker run --rm --gpus all --shm-size=1g \
  -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -p 127.0.0.1:8002:8002 \
  -v "$PWD/serving/model_repository:/models:ro" "$TRITON_IMAGE" \
  tritonserver --model-repository=/models
```

The model configuration permits batch sizes up to 8, with preferred batches of 4 and 8, a 2 ms queue-delay budget and two execution instances per GPU. Tune these settings to device memory and workload characteristics.

## Measure client performance

```bash
curl --fail http://localhost:8000/v2/models/segformer/ready
python serving/client.py --requests 40 --concurrency 4
```

The client measures request latency and aggregate throughput on synthetic inputs, validating response shape and finite logits. It does not measure segmentation accuracy. Compare different concurrency levels and instance counts under identical hardware and model settings. Server metrics are available at http://localhost:8002/metrics.

References: [NVIDIA model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) · [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx).
