import torch 
import torch.nn as nn
import torch.nn.functional as F 

def df_loss(
  reg_logits: torch.Tensor, 
  target_dist: torch.Tensor,
  weight: torch.Tensor | None = None,
) -> torch.Tensor:
  """
  Inputs:
    (N, 4, reg_max) dfl
    (N, 4) continuous distance targets
  Returns:
    loss
  """ 
  tl = target_dist.long()
  tr = tl + 1
  wl = (tr.float() - target_dist).clamp(min=0)
  wr = (target_dist - tl.float()).clamp(min=0)  

  reg_flat = reg_logits.reshape(-1, reg_logits.shape[-1]) #(N * 4, reg_max)
  tl_flat = tl.flatten() #(N * 4)
  tr_flat = tr.flatten()
  wl_flat = wl.flatten()
  wr_flat = wr.flatten()

  loss_l = F.cross_entropy(reg_flat, tl_flat, reduction="none") * wl_flat
  loss_r = F.cross_entropy(reg_flat, tr_flat.clamp(max=reg_logits.shape[-1] - 1), reduction="none") * wr_flat
  loss = (loss_l + loss_r).view(target_dist.shape)

  if weight is not None:
    return (loss.mean(dim=-1) * weight).sum()

  return loss.mean()

"""Distribution Focal Loss-style integration layer (YOLOv8 style)."""
class DFL(nn.Module):
  def __init__(self, reg_max: int = 16) -> None:
    super().__init__()
    self.reg_max = reg_max
    self.register_buffer("project", torch.arange(reg_max, dtype=torch.float32)) #(reg_max,)

  def forward(self, x: torch.Tensor):
    """
    Inputs:
      x: (B, 4 * reg_max, N)
    Returns:
      (B, 4, N)
    """
    b, _, n = x.shape
    x = x.view(b, 4, self.reg_max, n).softmax(dim=2) #(B, 4, reg_max, N) (softmax)
    return (x * self.project.view(1, 1, -1, 1)).sum(dim=2)   # (B, 4, reg_max, N) * (1, 1, reg_max, 1) = (B, 4, N)
