"""Evaluate segmentation masks on a specimen-disjoint manifest.

CSV columns: specimen_id, split, prediction, target. Paths are relative to
the manifest. Masks must use class IDs 0/1 or binary values 0/255.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mineralvision.metrics import SegmentationIoU


def read_manifest(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"specimen_id", "split", "prediction", "target"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Manifest is empty or missing required columns")
    groups = {}
    targets = set()
    for row in rows:
        if any(not row.get(k, "").strip() for k in required):
            raise ValueError("Empty manifest field")
        specimen, split = row["specimen_id"], row["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split: {split}")
        if specimen in groups and groups[specimen] != split:
            raise ValueError(f"Specimen leakage: {specimen}")
        groups[specimen] = split
        target = (path.parent / row["target"]).resolve()
        if target in targets:
            raise ValueError(f"Duplicate target: {target}")
        targets.add(target)
    return rows


def load_mask(path):
    with Image.open(path) as im:
        x = np.array(im)
    if x.ndim != 2:
        raise ValueError(f"Expected single-channel mask: {path}")
    if np.isin(x, [0, 1]).all():
        return x.astype(np.uint8)
    if np.isin(x, [0, 255]).all():
        return (x == 255).astype(np.uint8)
    raise ValueError(f"Invalid mask values: {path}")


def evaluate(path, split="test"):
    path = Path(path)
    rows = [r for r in read_manifest(path) if r["split"] == split]
    if not rows:
        raise ValueError(f"No observations in {split}")
    overall = SegmentationIoU()
    specimens = {}
    for row in rows:
        pred = load_mask(path.parent / row["prediction"])
        target = load_mask(path.parent / row["target"])
        overall.update(pred, target)
        specimens.setdefault(row["specimen_id"], SegmentationIoU()).update(pred, target)
    scores = overall.per_class()
    return {"split": split, "images": len(rows), "specimens": len(specimens),
            "dataset_miou": overall.mean(),
            "class_iou": [float(s) if np.isfinite(s) else None for s in scores],
            "specimen_mean_iou": {k: v.mean() for k, v in sorted(specimens.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    a = p.parse_args()
    print(json.dumps(evaluate(a.manifest, a.split), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
