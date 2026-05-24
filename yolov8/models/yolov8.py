"""
Pipeline:
    Image -> Backbone -> Neck (PAN + FPN) -> Head (multi-level) -> Decode

    The raw head outputs are:
      cls_logits: (B, num_classes, H_l, W_l)   for each level l in {N3, N4, N5}
      reg_logits: (B, 4 * reg_max, H_l, W_l)   distribution focal logits per edge
"""

import torch
import torch.nn as nn
from torchvision.ops import batched_nms

from .backbone import Backbone
from .neck import Neck
from .head import Head
from .components.utils import YOLO_SCALES

from losses.dfl import DFL
from losses.utils import make_anchors, dist2bbox, cxcywh_to_xyxy
# from ..losses.utils import 

from dataclasses import dataclass
from typing import List, Sequence, Tuple

@dataclass(frozen=True)
class YOLOConfig:
  scale: str="s"
  num_classes: int=10 #VisDrone 10 classes
  reg_max: int=16
  strides: Tuple[int, int, int] = (8, 16, 32)

class Yolov8(nn.Module):
  """ Full YOLOv8 detector """
  def __init__(self, cfg: YOLOConfig | None = None) -> None:
    super().__init__()
    self.cfg = cfg or YOLOConfig()
    if self.cfg.scale not in YOLO_SCALES:
      raise ValueError(f"Unknown scale: {self.cfg.scale}")

    self.backbone = Backbone(scale=self.cfg.scale)
    self.neck = Neck(scale=self.cfg.scale)
    self.head = Head(scale=self.cfg.scale, reg_max=self.cfg.reg_max, num_classes=self.cfg.num_classes)
    self.dfl = DFL(self.cfg.reg_max)

  @property
  def strides(self):
    return self.cfg.strides
  
  def forward(self, x):
    out_backbone = self.backbone(x)
    out_neck = self.neck(out_backbone)
    out_head = self.head(out_neck) 

    return out_head #list of (cls, reg) per level
  
  @torch.no_grad()
  def predict(self, 
    x: torch.Tensor, 
    score_thr: float=0.05,
    iou_thr: float = 0.45
  ):
    outs = self.forward(x)
    b = x.shape[0]
    cls_list, reg_list, sizes = [], [], []

    #B1: Flatten multi-level
    for cls, reg in outs:
      h, w = cls.shape[-2:]
      sizes.append((h, w))
      cls_list.append(cls.view(b, cls.shape[1], -1)) #(B, C, HW)
      reg_list.append(reg.view(b, reg.shape[1], -1)) #(B, 4*reg, HW)
    cls_all = torch.cat(cls_list, dim=-1)
    reg_all = torch.cat(reg_list, dim=-1) #(B, 4 * reg, N)

    #B2: DFL decode
    dist = self.dfl(reg_all) #(B, 4, N)
    anchors, strides = make_anchors(sizes, self.strides, x.device, x.dtype)
    #scale distances by stride
    dist = dist.permute(0, 2, 1) * strides #(B, N, 4)
    boxes = dist2bbox(dist, anchors) #(B, N, 4) xyxy

    #B3: Cls scores
    scores = cls_all.sigmoid() #(B, C, N)
    max_scores, max_cls = scores.max(dim=1) #(B, N)
    results = []
    img_h, img_w = x.shape[-2:]
    for i in range(b):
      keep = max_scores[i] > score_thr
      boxes_i = boxes[i, keep]
      scores_i = max_scores[i, keep]
      cls_i = max_cls[i, keep]
      boxes_i[:, [0, 2]] = boxes_i[:, [0, 2]].clamp(0, img_w)
      boxes_i[:, [1, 3]] = boxes_i[:, [1, 3]].clamp(0, img_h)
      keep_nms = batched_nms(boxes_i, scores_i, cls_i, iou_thr)
      boxes_i = boxes_i[keep_nms]
      scores_i = scores_i[keep_nms]
      cls_i = cls_i[keep_nms]
      results.append((boxes_i, scores_i, cls_i))

    return results
  
def build_yolov8(scale: str = "s", num_classes: int=10, reg_max: int=16):
  return Yolov8(YOLOConfig(scale=scale, num_classes=num_classes, reg_max=reg_max))
  
  
