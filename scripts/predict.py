import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
import numpy as np

from yolov8 import Yolov8, YOLOConfig, build_yolov8

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="prediction.jpg")
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--score-thr", type=float, default=0.2)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--scale", type=str, default="s")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = build_yolov8(YOLOConfig(scale=args.scale, num_classes=args.num_classes)).to(args.device)
    ckpt = torch.load(args.weights, map_location=args.device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=True)
    model.eval()

    img = Image.open(args.image).convert("RGB")
    w0, h0 = img.size
    img_r = img.resize((args.img_size, args.img_size))

    arr = torch.from_numpy(np.asarray(img_r, dtype="float32").transpose(2, 0, 1)) / 255.0
    arr = arr.unsqueeze(0).to(args.device)
    with torch.no_grad():
        (pxyxy, scores, classes), = model.predict(arr, score_thr=args.score_thr)
        if pxyxy.numel():
            # keep = nms(pxyxy, scores, args.nms_thr)
            # pxyxy = pxyxy[keep]; scores = scores[keep]; classes = classes[keep]

            sx = w0 / args.img_size
            sy = h0 / args.img_size
            pxyxy = pxyxy.cpu()
            pxyxy[:, [0, 2]] *= sx
            pxyxy[:, [1, 3]] *= sy

            draw = ImageDraw.Draw(img)
            for box, s, c in zip(pxyxy, scores.cpu(), classes.cpu()):
                draw.rectangle(box.tolist(), outline="red", width=2)
                draw.text((box[0], max(0, box[1] - 10)), f"cls{int(c)} {s:.2f}", fill="red")
        img.save(args.out)
        print(f'Save -> {args.out}')

if __name__ == "__main__":
    main()