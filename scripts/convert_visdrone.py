import argparse
from pathlib import Path

from PIL import Image


VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor",
]

def convert_split(src: Path, dst: Path, split: str) -> None:
    img_src = src / "images"
    ann_src = src / "annotations"
    img_dst = dst / "images" / split
    lbl_dst = dst / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(img_src.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        ann_path = ann_src / (img_path.stem + ".txt")
        if not ann_path.exists():
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        yolo_lines = []
        with ann_path.open() as fh:
            for line in fh:
                parts = line.strip().strip(",").split(",")
                if len(parts) < 6:
                    continue
                x1, y1, bw, bh, score, cls = [int(float(p)) for p in parts[:6]]
                if score == 0 or cls in (0, 11):
                    continue
                if bw <= 0 or bh <= 0:
                    continue
                cx = (x1 + bw / 2) / w
                cy = (y1 + bh / 2) / h
                nw = bw / w
                nh = bh / h
                if not (0 <= cx <= 1 and 0 <= cy <= 1):
                    continue
                yolo_lines.append(f"{cls - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not yolo_lines:
            continue
        # Symlink image (saves disk) and write labels.
        target_img = img_dst / img_path.name
        if target_img.exists():
            target_img.unlink()
        target_img.symlink_to(img_path.resolve())
        (lbl_dst / (img_path.stem + ".txt")).write_text("\n".join(yolo_lines))
        
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Root holding VisDrone2019-DET-{train,val} subfolders")
    ap.add_argument("--dst", required=True, help="Destination YOLO-format root")
    args = ap.parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    for split, sub in [("train", "VisDrone2019-DET-train"), ("val", "VisDrone2019-DET-val")]:
        sub_src = src / sub
        if sub_src.exists():
            print(f"Converting {sub} -> {split}")
            convert_split(sub_src, dst, split)
        else:
            print(f"[warn] Missing {sub_src}; skipped")
    print("Done.")

if __name__ == "__main__":
    main()