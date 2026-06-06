import argparse
import os
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader

from yolov8 import Yolov8, YOLOConfig, build_yolov8
from yolov8.data.yolo_dataset import YOLODataset, yolo_collate_fn

def cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x1 = torch.maximum(a[:, None, 0], b[None, :, 0])
    y1 = torch.maximum(a[:, None, 1], b[None, :, 1])
    x2 = torch.minimum(a[:, None, 2], b[None, :, 2])
    y2 = torch.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a_area = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    b_area = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = a_area[:, None] + b_area[None, :] - inter + 1e-7
    return inter / union

def compute_map(
  all_dets: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
  all_gts: List[Tuple[torch.Tensor, torch.Tensor]],
  num_classes: int,
  iou_thr: float = 0.5,
) -> float:
    """mAP@0.5"""
    aps = []
    for c in range(num_classes):
        # Collect (score, is_tp) across all images and the total number of GTs.
        records = []
        n_gt = 0
        for (dboxes, dscores, dcls), (gboxes, gcls) in zip(all_dets, all_gts):
            mask_d = dcls == c
            dboxes_c = dboxes[mask_d]
            dscores_c = dscores[mask_d]
            mask_g = gcls == c
            gboxes_c = gboxes[mask_g]
            n_gt += gboxes_c.shape[0]

            if dboxes_c.numel() == 0:
                continue

            #Sort detections by score desc.
            order = torch.argsort(dscores_c, descending=True)
            dboxes_c = dboxes_c[order]
            dscores_c = dscores_c[order]
            matched = torch.zeros(gboxes_c.shape[0], dtype=torch.bool)
            if gboxes_c.numel():
                ious = iou_xyxy(dboxes_c, gboxes_c) 
            
            #Match each predicted boxes for each GTs (with iou_thr and matched)
            for i in range(dboxes_c.shape[0]):
                is_tp = False
                if gboxes_c.numel():
                    best_j = int(torch.argmax(ious[i])) 
                    if ious[i, best_j] >= iou_thr and not matched[best_j]:
                        is_tp = True
                        matched[best_j] = True
                records.append((float(dscores_c[i]), 1 if is_tp else 0))
        if n_gt == 0:
            continue

        if not records:
            aps.append(0.0)
            continue
        #mAP Precision-Recall curve meaning: sort by confidence and calculate
        records.sort(key=lambda x: -x[0])
        tp = 0
        fp = 0
        precisions = []
        recalls = []
        for _, is_tp in records:
            tp += is_tp
            fp += (not is_tp)
            precisions.append(tp / (tp + fp))
            recalls.append(tp / n_gt)
        # 11-point interpolated AP (Pascal VOC style).
        ap = 0.0
        for t in [i / 10 for i in range(11)]:
            p = max((p for p, r in zip(precisions, recalls) if r >= t), default=0.0)
            ap += p / 11
        aps.append(ap)
    return sum(aps) / max(len(aps), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--score-thr", type=float, default=0.05)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--scale", type=str, default="s")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = build_yolov8(YOLOConfig(scale=args.scale, num_classes=args.num_classes)).to(args.device)
    ckpt = torch.load(args.weights, map_location=args.device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    model.eval()

    ds = YOLODataset(args.data, split=args.split, img_size=args.img_size, num_classes=args.num_classes)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=yolo_collate_fn)

    all_dets, all_gts = [], []
    with torch.no_grad():
        for img, labels, boxes in loader:
            imgs = img.to(args.device)
            preds = model.predict(imgs, score_thr=args.score_thr)
            for pred, gl, gb in zip(preds, labels, boxes):
                pxyxy, scores, classes = pred
                if pxyxy.numel():
                    # keep = nms(pxyxy, scores, args.nms_thr)
                    # all_dets.append((pxyxy[keep].cpu(), scores[keep].cpu(), classes[keep].cpu()))
                    all_dets.append((pxyxy.cpu(), scores.cpu(), classes.cpu()))
                else:
                    all_dets.append((torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long)))
                all_gts.append((gb.cpu(), gl.cpu()))
    mAP = compute_map(all_dets, all_gts, args.num_classes, iou_thr=0.5)
    print(f"mAP@0.5 = {mAP:.4f}")


if __name__ == "__main__":
    main()


    

