import argparse
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from yolov8 import Yolov8, YOLOConfig, build_yolov8, DetectionLoss
from yolov8.data.yolo_dataset import YOLODataset, yolo_collate_fn

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True, help="Dataset root containing images/ labels/")
    p.add_argument("--scale", type=str, default="s", choices=list("nsmlx"))
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=str, default="runs/yolov8")
    p.add_argument("--log-every", type=int, default=2)
    return p.parse_args()

def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_ds = YOLODataset(args.data, split="train", img_size=args.img_size, num_classes=args.num_classes)
    val_ds = None
    try:
        val_ds = YOLODataset(args.data, split="val", img_size=args.img_size, num_classes=args.num_classes)
    except (FileNotFoundError, RuntimeError):
        print("[warn] No val split found; skipping eval.")
    
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=yolo_collate_fn, pin_memory=True, drop_last=True,
    )

    model = build_yolov8(YOLOConfig(scale=args.scale, num_classes=args.num_classes)).to(device)
    loss = DetectionLoss(
      num_classes=args.num_classes, reg_max=model.cfg.reg_max, strides=model.cfg.strides,
    )

    # Parameter groups per YOLOv8 convention (no weight decay for BN/bias).
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".bias") or "bn" in name.lower() or p.ndim == 1:
            no_decay.append(p)
        else:
            decay.append(p)
    optim = torch.optim.SGD(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr, momentum=args.momentum, nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[info] Model params: {n_params:.2f}M")

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        agg = {"loss": 0.0, "loss_cls": 0.0, "loss_box": 0.0, "loss_dfl": 0.0}
        n_batches = 0
        for step, (imgs, labels, boxes) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            preds = model(imgs)
            losses = loss(preds, labels, boxes)
            optim.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optim.step()
            for k in agg:
                agg[k] += losses[k].detach().item()
            n_batches += 1
            if (step + 1) % args.log_every == 0:
                print(
                    f"ep {epoch+1}/{args.epochs} step {step+1}/{len(train_loader)} "
                    f"loss={losses['loss']:.3f} cls={losses['loss_cls']:.3f} "
                    f"box={losses['loss_box']:.3f} dfl={losses['loss_dfl']:.3f} "
                    f"pos={losses['n_pos']}"
                )
        scheduler.step()
        dt = time.time() - t0
        print(
            f"[epoch {epoch+1}] "
            + " ".join(f"{k}={v / max(n_batches, 1):.4f}" for k, v in agg.items())
            + f" time={dt:.1f}s lr={optim.param_groups[0]['lr']:.4f}"
        )
        ckpt = out_dir / f"yolov8{args.scale}_ep{epoch+1:03d}.pt"
        torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__, "epoch": epoch + 1}, ckpt)

    print(f"[done] Weights saved in {out_dir}")

if __name__ == "__main__":
    main()

    

