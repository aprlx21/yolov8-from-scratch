import torch
import math

def _wh_to_corners(boxes: torch.Tensor) -> torch.Tensor:
  """
  Input: cx, cy, w, h
  Output: x1, y1, x2, y2
  """

  cx, cy, w, h = boxes.unbind(-1)
  x1 = cx - w * 0.5
  y1 = cy - h * 0.5
  x2 = cx + w * 0.5
  y2 = cy + h * 0.5
  return torch.stack([x1, y1, x2, y2], dim=-1)

def bbox_iou(
  boxes1: torch.Tensor, #xyxy (N, 4)
  boxes2: torch.Tensor, #xyxy (N, 4)
  eps: float=1e-7
) -> torch.Tensor:
  inter_x1 = torch.maximum(boxes1[..., 0], boxes2[..., 0])
  inter_y1 = torch.maximum(boxes1[..., 1], boxes2[..., 1])

  inter_x2 = torch.minimum(boxes1[..., 2], boxes2[..., 2])
  inter_y2 = torch.minimum(boxes1[..., 3], boxes2[..., 3])
  inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

  pred_area = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=0) * (boxes1[..., 3] - boxes1[..., 1]).clamp(min=0)
  gt_area = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=0) * (boxes2[..., 3] - boxes2[..., 1]).clamp(min=0)
  union_area = pred_area + gt_area - inter_area
  union_area = union_area.clamp(min=eps)

  return inter_area / union_area

def pairwise_bbox_iou(
  boxes1: torch.Tensor, #xyxy (N, 4)
  boxes2: torch.Tensor, #xyxy (M, 4)
  eps: float=1e-7
) -> torch.Tensor:
  area_1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0) #(N,)
  area_2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0) #(M,)
  x1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
  x2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
  y1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
  y2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
  inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0) #(N, M)
  union = area_1[:, None] + area_2[None, :] - inter + eps #(N, M)
  return inter / union
  

def ciou_loss(
  pred_c: torch.Tensor, #cx, cy, w, h
  gt_c: torch.Tensor, #cx, cy, w, h
  eps: float=1e-7
) -> torch.Tensor:
  pc = _wh_to_corners(pred_c) #coord
  gc = _wh_to_corners(gt_c) #coord

  enc_x1 = torch.minimum(pc[..., 0], gc[..., 0])
  enc_y1 = torch.minimum(pc[..., 1], gc[..., 1])
  enc_x2 = torch.maximum(pc[..., 2], gc[..., 2])
  enc_y2 = torch.maximum(pc[..., 3], gc[..., 3])

  cxp = pred_c[..., 0]
  cyp = pred_c[..., 1]
  wp = pred_c[..., 2].clamp(min=eps)
  hp = pred_c[..., 3].clamp(min=eps)
  cxg = gt_c[..., 0]
  cyg = gt_c[..., 1]
  wg = gt_c[..., 2].clamp(min=eps)
  hg = gt_c[..., 3].clamp(min=eps)

  iou = bbox_iou(pc, gc)
  v = (4 / (math.pi ** 2)) * ((torch.atan(wp/hp) - torch.atan(wg/hg)) ** 2)
  c2 = ((enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2).clamp(min=eps)
  d2 = (cxp - cxg) ** 2 + (cyp - cyg) ** 2
  with torch.no_grad():
    alpha = v / (1 - iou + v + eps)

  loss = 1.0 - iou + d2 / c2 + alpha * v
  return loss




