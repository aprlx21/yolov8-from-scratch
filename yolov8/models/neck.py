import torch
import torch.nn as nn

from .components.utils import YOLO_SCALES, _scale_width, _scale_depth
from .components.c2f import C2f
from .components.conv import Conv

#bottom-up
class PAN(nn.Module):
  def __init__(self, scale: str="s"):
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")
    s = YOLO_SCALES[scale]
    c3 = _scale_width(256, s)
    c4 = _scale_width(512, s)
    c5 = _scale_width(512, s, ratio=True)

    #core
    self.up_p5 = nn.Upsample(scale_factor=2.0, mode="nearest") 

    self.c2f_p4 = C2f(c4 + c5, c4, shortcut=False, n=_scale_depth(3, s))
    self.up_p4 = nn.Upsample(scale_factor=2.0, mode="nearest") 

    self.c2f_p3 = C2f(c3 + c4, c3, shortcut=False, n=_scale_depth(3, s))
  
  def forward(self, x):
    p5 = x["p5"]
    concat_p45 = torch.cat((x["p4"], self.up_p5(p5)), 1)

    p4 = self.c2f_p4(concat_p45)
    concat_p345 = torch.cat((x["p3"], self.up_p4(p4)), 1)

    p3 = self.c2f_p3(concat_p345)

    return {"p3": p3, "p4": p4, "p5": p5}

#top-down
class FPN(nn.Module):
  def __init__(self, scale: str="s"):
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")
    s = YOLO_SCALES[scale]

    c3 = _scale_width(256, s)
    c4 = _scale_width(512, s)
    c5 = _scale_width(512, s, ratio=True)

    #core
    self.conv_p3 = Conv(c3, c3, k=3, s=2)

    self.c2f_p4 = C2f(c3 + c4, c4, shortcut=False, n=_scale_depth(3, s))
    self.conv_p4 = Conv(c4, c4, k=3, s=2)

    self.c2f_p5 = C2f(c4 + c5, c5, shortcut=False, n=_scale_depth(3, s))

  def forward(self, x):
    p3 = x["p3"]
    concat_p34 = torch.cat((self.conv_p3(p3), x["p4"]), 1)
    
    p4 = self.c2f_p4(concat_p34)
    concat_345 = torch.cat((self.conv_p4(p4), x["p5"]), 1)

    p5 = self.c2f_p5(concat_345)

    return {"p3": p3, "p4": p4, "p5": p5}

class Neck(nn.Module):
  def __init__(self, scale: str="s"):
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")
    
    self.pan = PAN(scale=scale)
    self.fpn = FPN(scale=scale)

  def forward(self, x):
    x = self.pan(x)
    x = self.fpn(x)
    return x