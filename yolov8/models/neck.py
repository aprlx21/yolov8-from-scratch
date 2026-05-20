import torch
import torch.nn as nn

from .components.utils import YOLO_SCALES, _scale_width, _scale_depth
from .components.c2f import C2f
from .components.conv import Conv

class Neck(nn.Module):
  def __init__(self, scale: str="s") -> None:
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")

    s = YOLO_SCALES[scale]
    c3 = _scale_width(256, s)
    c4 = _scale_width(512, s)
    c5 = _scale_width(512, s, ratio=True)
    
    #--- FPN ---
    self.up_p5 = nn.Upsample(scale_factor=2.0, mode="nearest")
    self.c2f_f_p4 = C2f(c4 + c5, c4, shortcut=False, n=_scale_depth(3, s))

    self.up_p4 = nn.Upsample(scale_factor=2.0, mode="nearest")
    self.c2f_f_p3 = C2f(c3 + c4, c3, shortcut=False, n=_scale_depth(3, s))

    #--- PAN ---
    self.conv_p3 = Conv(c3, c3, k=3, s=2)
    self.c2f_p_p4 = C2f(c3 + c4, c4, shortcut=False, n=_scale_depth(3, s))

    self.conv_p4 = Conv(c4, c4, k=3, s=2)
    self.c2f_p_p5 = C2f(c4 + c5, c5, shortcut=False, n=_scale_depth(3, s))

  def forward(self, x):
    p3_backbone = x["p3"]
    p4_backbone = x["p4"]
    p5_backbone = x["p5"]

    # ---- FPN (Top-down) ----
    p5_up = self.up_p5(p5_backbone)
    fpn_p4 = self.c2f_f_p4(torch.cat((p4_backbone, p5_up), 1))
    
    fpn_p4_up = self.up_p4(fpn_p4)
    fpn_p3 = self.c2f_f_p3(torch.cat((p3_backbone, fpn_p4_up), 1))

    # ---- PAN (Bottom-up) ----
    p3_down = self.conv_p3(fpn_p3)
    pan_p4 = self.c2f_p_p4(torch.cat((p3_down, fpn_p4), 1))
    
    p4_down = self.conv_p4(pan_p4)
    pan_p5 = self.c2f_p_p5(torch.cat((p4_down, p5_backbone), 1))
    return {"p3": fpn_p3, "p4": pan_p4, "p5": pan_p5}