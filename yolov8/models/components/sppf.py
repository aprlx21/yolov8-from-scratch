import torch
import torch.nn as nn
from .conv import Conv

class SPPF(nn.Module):
  def __init__(self, c_in: int, c_out: int, k=(5, 5, 5)) -> None:
    super().__init__()
    c_ = c_in // 2
    self.conv1 = Conv(c_in, c_, 1, 1)
    self.conv2 = Conv(c_ * 4, c_out, 1, 1)
    self.maxpools = nn.ModuleList(
      nn.MaxPool2d((k[i], k[i]), 1, k[i] // 2) for i in range(len(k)) 
    )
  
  def forward(self, x):
    x = self.conv1(x)
    y = [x]
    y.extend(maxpool(y[-1]) for maxpool in self.maxpools)
    return self.conv2(torch.cat(y, dim=1))