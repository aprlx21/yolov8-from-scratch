import torch 
import torch.nn as nn
import torch.nn.functional as F 

from dataclasses import dataclass 
from typing import List, Sequence, Tuple

def make_anchors(
  feat_sizes: Sequence[Tuple[int, int]], 
  strides: Sequence[int], 
  device,
  dtype,
):
  """
  Inputs:
    [(H1,W1), (H2,W2), (H3,W3)]
    Strides [8, 16, 32]
  Returns:
    anchor_points: (N, 2) in pixel coords
    stride_tensor: (N, 1)
  """
  anchor_points = []
  stride_tensor = []
  for (h, w), s in zip(feat_sizes, strides):
    #e.g. h=80, w=80, stride=8 => (0.5, 1.5, ... ) * 8
    #e.g
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * s #[10 20 30]
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * s #[100, 200]
    yy, xx = torch.meshgrid(ys, xs, indexing="ij") #[[100, 100, 100][200, 200, 200]], [10, 20, 30]x2
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1) #[10, 100], ...
    anchor_points.append(pts)
    stride_tensor.append(torch.full((h * w, 1), float(s), device=device, dtype=dtype))
  return torch.cat(anchor_points), torch.cat(stride_tensor)

def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
  """
  Inputs:
    (x1, y1, x2, y2)
  Returns:
    (cx, cy, w, h)
  """
  x1, y1, x2, y2 = boxes.unbind(-1)
  return torch.stack([
    (x1 + x2) * 0.5, 
    (y1 + y2) * 0.5, 
    (x2 - x1).clamp(min=0), 
    (y2 - y1).clamp(min=0)], 
  dim=-1)

def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
  """
  Inputs:
    (cx, cy, w, h)
  Returns:
    (x1, y1, x2, y2)
  """
  cx, cy, w, h = boxes.unbind(-1)
  return torch.stack([
    cx - w * 0.5,
    cy - h * 0.5,
    cx + w * 0.5,
    cy + h * 0.5,
  ], dim=-1)

def bbox2dist(
  anchor_points: torch.Tensor, 
  bbox_xyxy: torch.Tensor, 
  reg_max: int
) -> torch.Tensor:
  """
  Inputs:
    (ax, ay)
    (x1, y1, x2, y2)
    (reg_max)
  Returns:
    (l, t, r, b)
  """
  ax, ay = anchor_points.unbind(-1)
  x1, y1, x2, y2 = bbox_xyxy.unbind(-1)
  l = ax - x1
  t = ay - y1
  r = x2 - ax
  b = y2 - ay
  dist = torch.stack([l, t, r, b], dim=-1)
  return dist.clamp(min=0, max=reg_max - 1 - 1e-3)

def dist2bbox(
  anchor_dist: torch.Tensor,
  anchor_points: torch.Tensor
) -> torch.Tensor:
  """
  Inputs:
  (l, t, r, b) 
  (ax, ay)

  Outputs:
  (x1, y1, x2, y2)
  """
  l, t, r, b = anchor_dist.unbind(-1)
  ax, ay = anchor_points.unbind(-1)
  x1 = ax - l
  x2 = ax + r
  y1 = ay - t
  y2 = ay + b
  bbox = torch.stack([x1, y1, x2, y2], dim=-1)
  return bbox