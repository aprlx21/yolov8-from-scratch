import torch
import torch.nn as nn
from typing import Optional

class Conv(nn.Module):
  def __init__(self, c_in: int, c_out: int, k: int=1, s: int=1, p: Optional[int]=None, g: int=1) -> None:
    super().__init__()

    if p is None:
      p = k // 2

    self.conv = nn.Conv2d(c_in, c_out, k, s, p, bias=False, groups=g)
    self.bn = nn.BatchNorm2d(c_out)
    self.act = nn.SiLU()
  
  def forward(self, x):
    return self.act(self.bn(self.conv(x)))