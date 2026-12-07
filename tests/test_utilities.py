import numpy as np
import pytest
from mineralvision.data import pair_images
from mineralvision.metrics import SegmentationIoU
from mineralvision.tiles import tiles


def test_pairing(tmp_path):
    images, masks = tmp_path/"images", tmp_path/"masks"
    images.mkdir()
    masks.mkdir()
    for name in ("b", "a"):
        (images/f"{name}.png").touch()
        (masks/f"{name}.bmp").touch()
    assert [x.stem for x, _ in pair_images(images, masks)] == ["a", "b"]
    (masks/"b.bmp").unlink()
    with pytest.raises(ValueError):
        pair_images(images, masks)


def test_iou():
    metric = SegmentationIoU()
    metric.update([0, 1], [0, 1])
    metric.update([1, 1], [0, 1])
    np.testing.assert_allclose(metric.per_class(), [0.5, 2/3])
    assert metric.mean() == pytest.approx(7/12)


def test_absent_class():
    metric = SegmentationIoU()
    metric.update([0, 0], [0, 0])
    assert metric.mean() == 1


def test_invalid_label():
    with pytest.raises(ValueError):
        SegmentationIoU().update([2], [0])


def test_scaled_halos():
    width, height, scale = 17, 13, 4
    source = np.arange(width*height).reshape(height, width)
    expected = source.repeat(scale, 0).repeat(scale, 1)
    output = np.zeros_like(expected)
    coverage = np.zeros_like(source)
    for tile in tiles(width, height, 6, halo=2):
        x0,y0,x1,y1 = tile.core
        cx0,cy0,cx1,cy1 = tile.context
        context = source[cy0:cy1,cx0:cx1].repeat(scale,0).repeat(scale,1)
        output[y0*scale:y1*scale,x0*scale:x1*scale] = context[tile.crop_slices(scale)]
        coverage[y0:y1,x0:x1] += 1
    np.testing.assert_array_equal(output, expected)
    assert np.all(coverage == 1)
