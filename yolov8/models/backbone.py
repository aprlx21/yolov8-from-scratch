import torch
import torch.nn as nn
from typing import Dict

from .components.conv import Conv 
from .components.c2f import C2f
from .components.sppf import SPPF
from .components.utils import YOLO_SCALES, _scale_width, _scale_depth

#backbone module
class Backbone(nn.Module):
  def __init__(self, scale: str="s", in_channels: int=3) -> None:
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")
    s = YOLO_SCALES[scale]

    #scale
    c1 = _scale_width(64, s)
    c2 = _scale_width(128, s)
    c3 = _scale_width(256, s)
    c4 = _scale_width(512, s)
    c5 = _scale_width(512, s, ratio=True)

    #core: pyramid 1->2->3->4->5
    self.stem = Conv(in_channels, c1, k=3, s=2)

    self.conv_p2 = Conv(c1, c2, k=3, s=2)
    self.c2f_p2 = C2f(c2, c2, n=_scale_depth(3, s), shortcut=True)
    
    self.conv_p3 = Conv(c2, c3, k=3, s=2)
    self.c2f_p3 = C2f(c3, c3, n=_scale_depth(6, s), shortcut=True)
    
    self.conv_p4 = Conv(c3, c4, k=3, s=2)
    self.c2f_p4 = C2f(c4, c4, n=_scale_depth(6, s), shortcut=True)
    
    self.conv_p5 = Conv(c4, c5, k=3, s=2)
    self.c2f_p5 = C2f(c5, c5, n=_scale_depth(3, s), shortcut=True)
    
    self.sppf = SPPF(c5, c5) 

    #config output channels
    self.out_channels: Dict[str, int] = {"c3": c3, "c4": c4, "c5": c5}
  
  def forward(self, x):
    p1 = self.stem(x)
    p2 = self.c2f_p2(self.conv_p2(p1))
    p3 = self.c2f_p3(self.conv_p3(p2))
    p4 = self.c2f_p4(self.conv_p4(p3))
    p5 = self.sppf(self.c2f_p5(self.conv_p5(p4)))
    
    return {"p3": p3, "p4": p4, "p5": p5}