import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
transformers = pytest.importorskip("transformers")
from mineralvision.export import export_model


def test_segformer_dynamic_batch_export(tmp_path):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = transformers.SegformerConfig(
        num_labels=2, depths=[1,1,1,1], hidden_sizes=[8,16,32,64],
        num_attention_heads=[1,2,4,8], decoder_hidden_size=16
    )
    model = transformers.SegformerForSemanticSegmentation(config)
    export_model(model, tmp_path / "model.onnx")
