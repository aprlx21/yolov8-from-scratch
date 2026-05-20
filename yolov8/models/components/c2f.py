import torch
import torch.nn as nn
from typing import Optional
from .conv import Conv

class Bottleneck(nn.Module):
  def __init__(self, c_in: int, c_out:int, k=(3, 3), shortcut: bool=True, g: int=1, e: float=0.5) -> None:
    super().__init__()
    self.shortcut = shortcut and c_in == c_out
    c_ = max(1, int(c_in * e))
    self.conv1 = Conv(c_in, c_, k=k[0], s=1)
    self.conv2 = Conv(c_, c_out, k=k[1], s=1, g=g)
   
  
  def forward(self, x):
    return x + self.conv2(self.conv1(x)) if self.shortcut else self.conv2(self.conv1(x))

class C2f(nn.Module):
  def __init__(self, c_in: int, c_out:int, n: int=1, shortcut: bool=True, g: int=1, e: float=0.5) -> None:
    super().__init__()
    c_half = max(1, c_out // 2)
    self.conv1 = Conv(c_in, c_out, k=1, s=1)
    self.conv2 = Conv((n + 2) * c_half, c_out, k=1, s=1)
    self.bottlenecks = nn.ModuleList(
      Bottleneck(c_half, c_half, (3, 3), shortcut, g, e=1.0) for _ in range(n)
    )
  
  def forward(self, x):
    y = self.conv1(x)
    y = list(y.chunk(2, 1))
    y.extend(
      bottleneck(y[-1]) for bottleneck in self.bottlenecks
    )
    return self.conv2(torch.cat(y, dim=1))
