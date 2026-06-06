import torch
import torch.nn as nn
import math

from .components.conv import Conv
from .components.utils import YOLO_SCALES, _scale_width, _scale_depth

class Detect(nn.Module):
  def __init__(self, channels: int, reg_max: int=16, num_classes: int=10) -> None:
      super().__init__()
      
      #bbox
      self.convbb_1 = Conv(channels, channels, 3, 1)
      self.convbb_2 = Conv(channels, channels, 3, 1)
      self.convbb_2d = nn.Conv2d(channels, 4 * reg_max, 1, 1)
      
      #cls
      self.convcls_1 = Conv(channels, channels, 3, 1)
      self.convcls_2 = Conv(channels, channels, 3, 1)
      self.convcls_2d = nn.Conv2d(channels, num_classes, 1, 1)
      self.num_classes = num_classes
  
  def forward(self, x):
    bb_out = self.convbb_2d(self.convbb_2(self.convbb_1(x)))
    cls_out = self.convcls_2d(self.convcls_2(self.convcls_1(x)))
    return (cls_out, bb_out)

  def bias_init(self, stride: int, img_size: int = 640) -> None:
    nn.init.constant_(self.convbb_2d.bias, 1.0)
    prior = 5.0 / self.num_classes / (img_size / stride) ** 2
    nn.init.constant_(self.convcls_2d.bias, math.log(prior / (1.0 - prior)))

class Head(nn.Module):
  def __init__(self, scale: str="s", reg_max: int=16, num_classes: int=10):
    super().__init__()
    if scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {scale}")
    s = YOLO_SCALES[scale]

    #scale
    self.c3 = _scale_width(256, s)
    self.c4 = _scale_width(512, s)
    self.c5 = _scale_width(512, s, ratio=True)

    self.detect_p3 = Detect(self.c3, reg_max, num_classes)
    self.detect_p4 = Detect(self.c4, reg_max, num_classes)
    self.detect_p5 = Detect(self.c5, reg_max, num_classes)

    self.reg_max = reg_max 
    self.num_classes = num_classes
    self.bias_init()

  def bias_init(self, strides=(8, 16, 32), img_size: int = 640) -> None:
    for detect, stride in zip((self.detect_p3, self.detect_p4, self.detect_p5), strides):
      detect.bias_init(stride, img_size)
  
  def forward(self, x):
    p3 = self.detect_p3(x["p3"])
    p4 = self.detect_p4(x["p4"])
    p5 = self.detect_p5(x["p5"])

    return [p3, p4, p5]
