import pytest
pytest.importorskip("PIL")
from PIL import Image
import numpy as np
from mineralvision.evaluate import evaluate, read_manifest


def test_specimen_leakage(tmp_path):
    p = tmp_path / "manifest.csv"
    p.write_text("specimen_id,split,prediction,target\na,train,p1.png,t1.png\na,test,p2.png,t2.png\n")
    with pytest.raises(ValueError, match="Specimen leakage"):
        read_manifest(p)


def test_per_specimen_scores(tmp_path):
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(tmp_path/"p.png")
    Image.fromarray(np.array([[0, 1]], dtype=np.uint8)).save(tmp_path/"t.png")
    p = tmp_path/"manifest.csv"
    p.write_text("specimen_id,split,prediction,target\na,test,p.png,t.png\n")
    result = evaluate(p)
    assert result["dataset_miou"] == 1
    assert result["specimen_mean_iou"] == {"a": 1}
