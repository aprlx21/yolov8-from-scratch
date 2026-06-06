import torch 
import torch.nn as nn
import torch.nn.functional as F 

from dataclasses import dataclass 
from typing import List, Sequence, Tuple

from .ciou import ciou_loss
from .assigner import TAL
from .utils import make_anchors, xyxy_to_cxcywh, bbox2dist
from .dfl import df_loss

@dataclass
class LossWeights:
  cls: float = 0.5
  box: float = 7.5
  dfl: float = 1.5

class DetectionLoss(nn.Module):
  def __init__(
      self,
      num_classes: int = 10,
      strides: Sequence[int] = (8, 16, 32),
      reg_max: int = 16,
      topk: int = 10,
      weights: LossWeights | None = None,
  ) -> None:
    super().__init__()
    self.num_classes = num_classes
    self.strides = tuple(strides)
    self.reg_max = reg_max
    self.weights = weights or LossWeights()
    self.assigner = TAL(topk=topk, num_classes=num_classes)
  
  def forward(
    self, 
    preds: List[Tuple[torch.Tensor, torch.Tensor]],
    gt_labels: List[torch.Tensor],  #list[Tensor]
    gt_bboxes: List[torch.Tensor]#list[Tensor] (xyxy)
  ):
    device = preds[0][0].device
    dtype = preds[0][0].dtype
    batch_size = preds[0][0].shape[0]

    #B1: Flatten multi-level predictions
    cls_list, reg_list, sizes = [], [], []
    for cls, reg in preds:
      h, w = cls.shape[-2:]
      sizes.append((h, w))
      #cls (B, C, H, W) -> (B, HW, C)
      cls_list.append(cls.permute(0, 2, 3, 1).reshape(batch_size, h * w, -1))
      #reg (B, 4*reg_max, H, W) -> (B, HW, 4, reg_max)
      reg_list.append(reg.permute(0, 2, 3, 1).reshape(batch_size, h * w, 4, self.reg_max))
    cls_all = torch.cat(cls_list, dim=1) #(B, N, C)
    reg_all = torch.cat(reg_list, dim=1) #(B, N, 4, reg_max)

    #B2: Make anchors
    anchors_pix, strides_tensor = make_anchors(sizes, self.strides, device, dtype)  # (N,2),(N,1)
    anchors_strides = anchors_pix / strides_tensor

    #B3: Decode bbox
    pred_dist = reg_all.softmax(dim=-1).matmul(
      torch.arange(self.reg_max, device=device, dtype=dtype)
    ) #(B, N, 4)
    pred_dist_pix = pred_dist * strides_tensor 
    lt, rb = pred_dist_pix.split(2, dim=-1)
    x1y1 = anchors_pix - lt
    x2y2 = anchors_pix + rb
    pred_xyxy = torch.cat([x1y1, x2y2], dim=-1)
    scores_sig = cls_all.sigmoid()    

    total_loss_cls = cls_all.new_tensor(0.0)
    total_loss_box = cls_all.new_tensor(0.0)
    total_loss_dfl = cls_all.new_tensor(0.0)
    n_pos_total = 0           

    #Processing
    for i in range(batch_size):
      gl = gt_labels[i].to(device)
      gb = gt_bboxes[i].to(device)
      #B4: Task-Aligned Label Assignment (TAL)
      pos_mask, tgt_labels, tgt_bboxes, tgt_scores = self.assigner(
        scores_sig[i].detach(), 
        pred_xyxy[i].detach(),  #pixels
        anchors_pix, 
        gl, 
        gb #pixels
      )
      #B5: Loss calculation
      target_scores_sum = tgt_scores.sum().clamp(min=1.0)
      # --- Classification (BCE with soft targets) ---
      loss_cls_i = F.binary_cross_entropy_with_logits(
          cls_all[i],
          tgt_scores,
          reduction="none"
      ).sum()
      loss_cls_i = loss_cls_i / target_scores_sum
      total_loss_cls += loss_cls_i

      if pos_mask.any():
        # --- Box regression in pixel coords (CIOU loss) ---
        pred_boxes_pos = pred_xyxy[i][pos_mask]
        tgt_boxes_pos = tgt_bboxes[pos_mask]
        box_weights = tgt_scores.sum(dim=-1)[pos_mask]
        loss_box_i = ciou_loss(
          xyxy_to_cxcywh(pred_boxes_pos),
          xyxy_to_cxcywh(tgt_boxes_pos)
        )
        loss_box_i = (loss_box_i * box_weights).sum() / target_scores_sum
        total_loss_box += loss_box_i
        # --- DFL ---
        # convert target bbox to stride-unit distances
        strides_pos = strides_tensor[pos_mask]
        tgt_dist = bbox2dist(
          anchors_pix[pos_mask] / strides_pos,
          tgt_boxes_pos / strides_pos,
          self.reg_max
        )
        reg_logits_pos = reg_all[i][pos_mask] 
        loss_dfl_i = df_loss(reg_logits_pos, tgt_dist, weight=box_weights)
        loss_dfl_i = loss_dfl_i / target_scores_sum
        total_loss_dfl += loss_dfl_i
        n_pos_total += (pos_mask.sum().item())

    total_cls = total_loss_cls / batch_size
    total_box = total_loss_box / batch_size
    total_dfl = total_loss_dfl / batch_size

    total = (
      self.weights.cls * total_cls
      + self.weights.box * total_box
      + self.weights.dfl * total_dfl
    )

    return {
      "loss": total,
      "loss_cls": total_cls.detach(),
      "loss_box": total_box.detach(),
      "loss_dfl": total_dfl.detach(),
      "n_pos": n_pos_total
    }


        


  
