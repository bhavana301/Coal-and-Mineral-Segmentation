"""Match microscopy images and labels deterministically."""
from pathlib import Path

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _index(directory):
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in files:
                raise ValueError(f"Duplicate stem: {path.stem}")
            files[path.stem] = path
    return files


def pair_images(images, masks):
    x, y = _index(images), _index(masks)
    if not x:
        raise ValueError("No images found")
    if x.keys() != y.keys():
        raise ValueError(f"Unpaired images: {sorted(x.keys()-y.keys())}; "
                         f"unpaired masks: {sorted(y.keys()-x.keys())}")
    return [(x[key], y[key]) for key in sorted(x)]
