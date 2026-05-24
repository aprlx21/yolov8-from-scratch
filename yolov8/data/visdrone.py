import os
import cv2
import torch
from torch.utils.data import Dataset

VISDRONE_CLASSES = {
    1: 0, 2: 1, 3: 2, 4: 3,
    5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9
}

class VisDroneMini(Dataset):
    def __init__(self, root, img_size=640, max_samples=None):
        self.img_dir = os.path.join(root, "images")
        self.ann_dir = os.path.join(root, "annotations")
        self.img_size = img_size
        files = sorted(os.listdir(self.img_dir))
        self.files = files[:max_samples] if max_samples else files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img = cv2.imread(os.path.join(self.img_dir, fname))
        h0, w0 = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        sx, sy = self.img_size / w0, self.img_size / h0

        ann_path = os.path.join(self.ann_dir, fname.replace(".jpg", ".txt"))
        boxes, labels = [], []
        with open(ann_path) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    parts  = [x.strip() for x in line.split(",") if x != ""]
                    if len(parts) != 8:
                        continue
                    vals = list(map(int, parts))
                except ValueError:
                    print("Bad annotation:", line)
                    continue

                x, y, w, h, score, cat = vals[:6]
                if score == 0 or cat not in VISDRONE_CLASSES or w < 2 or h < 2:
                    continue
                x1 = x * sx; y1 = y * sy
                x2 = (x + w) * sx; y2 = (y + h) * sy
                boxes.append([x1, y1, x2, y2])
                labels.append(VISDRONE_CLASSES[cat])

        gt_boxes  = torch.tensor(boxes,  dtype=torch.float32) if boxes else torch.zeros(0, 4)
        gt_labels = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros(0, dtype=torch.long)
        return img, gt_labels, gt_boxes
