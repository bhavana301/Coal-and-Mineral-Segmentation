"""Non-overlapping core tiles with clipped context halos."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    core: tuple[int, int, int, int]
    context: tuple[int, int, int, int]

    def crop_slices(self, scale=1):
        if not isinstance(scale, int) or scale < 1:
            raise ValueError("scale must be a positive integer")
        x0, y0, x1, y1 = self.core
        cx, cy, _, _ = self.context
        return (slice((y0-cy)*scale, (y1-cy)*scale),
                slice((x0-cx)*scale, (x1-cx)*scale))


def tiles(width, height, size, halo=0):
    if any(not isinstance(v, int) for v in (width, height, size, halo)):
        raise ValueError("Tile geometry must use integers")
    if min(width, height, size) < 1 or halo < 0:
        raise ValueError("Invalid tile geometry")
    for y in range(0, height, size):
        for x in range(0, width, size):
            right, bottom = min(x+size, width), min(y+size, height)
            yield Tile((x, y, right, bottom),
                       (max(0,x-halo), max(0,y-halo),
                        min(width,right+halo), min(height,bottom+halo)))
