import os
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, default_collate

IMG_EXTS = (".jpg", ".jpeg", ".png")

class YOLODataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str="train",
        img_size: int = 640,
        num_classes: int = 10,
    ):
        self.root = Path(root)
        self.img_dir = self.root / "images" / split
        self.lbl_dir = self.root / "labels" / split
        self.img_size = img_size
        self.num_classes = num_classes
        if not self.img_dir.exists():
            raise FileNotFoundError(f"images dir not found: {self.img_dir}")
        self.samples: List[Path] = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not self.samples:
            raise RuntimeError(f"No images in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_labels(self, img_path):
      lbl_path = self.lbl_dir / f"{img_path.stem}.txt"

      if not lbl_path.exists():
          return (
              torch.zeros(0, dtype=torch.long),
              torch.zeros((0,4), dtype=torch.float32)
          )

      cls_list = []
      box_list = []

      with open(lbl_path) as f:
          for line in f:
              parts = line.strip().split()
              if len(parts) < 5:
                  continue
              c, cx, cy, w, h = map(float, parts[:5])
              cls_list.append(int(c))
              box_list.append([cx, cy, w, h])
      return (
          torch.tensor(cls_list, dtype=torch.long),
          torch.tensor(box_list, dtype=torch.float32)
      )

    def __getitem__(self, idx: int):
        path = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            w0, h0 = im.size
            im_r = im.resize((self.img_size, self.img_size))
        img = torch.from_numpy(
            np.asarray(im_r, dtype="float32").transpose(2, 0, 1)
        ) / 255.0

        labels, boxes_norm = self._load_labels(path)
        #from cxcywh to xyxy
        if boxes_norm.numel():
            cx, cy, w, h = boxes_norm.unbind(-1)
            cx = cx * self.img_size
            cy = cy * self.img_size
            w  = w  * self.img_size
            h  = h  * self.img_size
            x1 = (cx - w / 2).clamp(min=0, max=self.img_size)
            y1 = (cy - h / 2).clamp(min=0, max=self.img_size)
            x2 = (cx + w / 2).clamp(min=0, max=self.img_size)
            y2 = (cy + h / 2).clamp(min=0, max=self.img_size)
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        else:
            boxes_xyxy = torch.zeros(0, 4, dtype=torch.float32)
        return img, labels, boxes_xyxy

def yolo_collate_fn(batch):
    imgs, labels, boxes = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    return imgs, list(labels), list(boxes)
