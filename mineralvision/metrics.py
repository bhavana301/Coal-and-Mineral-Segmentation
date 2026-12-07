"""Dataset-level IoU using accumulated confusion counts."""
import numpy as np


class SegmentationIoU:
    def __init__(self, classes=2):
        if not isinstance(classes, int) or classes < 2:
            raise ValueError("classes must be an integer >= 2")
        self.classes = classes
        self.confusion = np.zeros((classes, classes), dtype=np.int64)

    def update(self, prediction, target):
        pred, truth = np.asarray(prediction), np.asarray(target)
        if pred.shape != truth.shape:
            raise ValueError("Prediction and target shapes differ")
        for v in (pred, truth):
            if v.dtype.kind not in "biu" or np.any(v < 0) or np.any(v >= self.classes):
                raise ValueError("Expected valid integer class labels")
        ids = truth.astype(np.int64).ravel()*self.classes + pred.astype(np.int64).ravel()
        self.confusion += np.bincount(ids, minlength=self.classes**2).reshape(self.classes, self.classes)

    def per_class(self):
        i = self.confusion.diagonal().astype(float)
        union = self.confusion.sum(0) + self.confusion.sum(1) - i
        return np.divide(i, union, out=np.full(self.classes, np.nan), where=union > 0)

    def mean(self):
        scores = self.per_class()
        return float(np.nanmean(scores)) if np.any(~np.isnan(scores)) else float("nan")
