from dataclasses import dataclass

#backbone scale width and depth
@dataclass(frozen=True)
class BackboneScale:
  depth: float
  width: float
  ratio: float
  max_channels: int=1024

YOLO_SCALES = {
  "n": BackboneScale(0.33, 0.25, 2.0),
  "s": BackboneScale(0.33, 0.5, 2.0),
  "m": BackboneScale(0.67, 0.75, 1.5), 
  "l": BackboneScale(1.0, 1.0, 1.0),
  "x": BackboneScale(1.0, 1.25, 1.0)
}

#scale ratio 8.0x
def _scale_width(c: int, scale: BackboneScale, ratio: bool=False) -> int:
  return min(max(round(c * scale.width * (scale.ratio if ratio else 1) / 8) * 8, 8), scale.max_channels)

def _scale_depth(n: int, scale: BackboneScale) -> int:
  return max(1, round(n * scale.depth))