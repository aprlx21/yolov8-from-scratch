import torch
import torch.nn as nn
from .ciou import pairwise_bbox_iou

from typing import Tuple

#assign positive and negative
class TAL(nn.Module): 
  def __init__(self, topk: int=10, alpha: float=0.5, beta: float=6.0, num_classes: int=10) -> None:
    super().__init__()
    self.topk = topk
    self.alpha = alpha
    self.beta = beta
    self.num_classes = num_classes
  
  @torch.no_grad()
  def forward(
    self,
    pred_scores: torch.Tensor, #(N, C) #sigmoid scores
    pred_bbox: torch.Tensor, #(N, 4)
    anchor_points: torch.Tensor, #(N, 2)
    gt_labels: torch.Tensor, #(M,)
    gt_bbox: torch.Tensor #(M, 4)
  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns:
    pos_mask (N, ) bool - positive anchors (False for neg)
    target_labels (N, ) long - class per positive (0 for neg)
    target_bbox (N, 4) xyxy - GT box per positive (0 for neg)
    target_scores (N, C) float - TAL score per positive
    """
    device = pred_bbox.device
    n = pred_bbox.shape[0]
    m = gt_bbox.shape[0]
    arange_n = torch.arange(n, device=device)

    if m == 0:
      pos_mask = torch.zeros(n, dtype=torch.bool, device=device)
      target_labels = torch.zeros(n, dtype=torch.long, device=device)
      target_bbox = torch.zeros(n, 4, dtype=pred_bbox.dtype, device=device)
      target_scores = torch.zeros(n, self.num_classes, dtype=pred_scores.dtype, device=device)
      return pos_mask, target_labels, target_bbox, target_scores
    
    #candidate: anchor center inside GT box
    x1, y1, x2, y2 = gt_bbox.unbind(-1)
    ax, ay = anchor_points.unbind(-1)
    inside = (
      (ax[:, None] >= x1[None, :]) &
      (ax[:, None] <= x2[None, :]) &
      (ay[:, None] >= y1[None, :]) &
      (ay[:, None] <= y2[None, :])  
    ) #(N, M)

    iou_scores = pairwise_bbox_iou(pred_bbox, gt_bbox) #(N, M)
    cls_scores = pred_scores[:, gt_labels] #(N, M)

    #metric_ij = s_ij^alpha * IoU(pred_ij, gt_ij)^beta
    metric = (cls_scores.clamp(min=1e-6) ** self.alpha) * (iou_scores.clamp(min=0) ** self.beta) #(N, M)
    metric = metric * inside.to(metric.dtype) #(N, M)

    #Top-k candidates per GT
    topk = min(self.topk, metric.shape[0])
    topk_metrics, topk_idx = metric.topk(topk, dim=0) #(topk, M)

    #Keep only positives with metric > 0
    topk_mask = topk_metrics > 0 #(topk, M)
    assign = torch.zeros_like(metric, dtype=torch.bool) #(N, M)
    col_idx = torch.arange(m, device=device).unsqueeze(0).expand_as(topk_idx) #(topk, M)
    assign[topk_idx[topk_mask], col_idx[topk_mask]] = True #(N, M)

    #Resolve conflicts: if anchor assigned to multiple GTs, keep highest IoU GT
    n_matches = assign.sum(dim=1)
    multi = n_matches > 1
    if multi.any():
      #for each anchor (multiple matches) zero out all except best IoU
      best_gt = iou_scores.argmax(dim=1) #(N,)
      override = torch.zeros_like(assign) #(N, M)
      override[arange_n[multi], best_gt[multi]] = True
      assign[multi] = override[multi]

    #GT for per positive anchor
    target_gt = assign.float().argmax(dim=1) #(N,)
    pos_mask = assign.any(dim=1) #(N,)

    #Labels per positive anchor
    target_labels = torch.full(
      (n,),
      0,
      dtype=torch.long,
      device=device
    )
    target_labels[pos_mask] = gt_labels[target_gt[pos_mask]]
    target_bbox = gt_bbox[target_gt] * pos_mask.unsqueeze(-1).to(gt_bbox.dtype)#(N, 4)
    
    #Target scores: normalize
    target_scores = torch.zeros(n, self.num_classes, device=device, dtype=pred_scores.dtype)
    if pos_mask.any():
      pos_iou = iou_scores[arange_n, target_gt] #(N,)
      #Normalize by per-GT max metric => best anchor gets ~winner IoU
      max_per_gt = metric.max(dim=0).values.clamp(min=1e-6) #(M,)
      norm_scores = metric[arange_n, target_gt] / max_per_gt[target_gt] * pos_iou #(N,)
      pos_idx = pos_mask.nonzero(as_tuple=True)[0]
      target_scores[pos_idx, target_labels[pos_idx]] = norm_scores[pos_idx]
      
    return pos_mask, target_labels, target_bbox, target_scores