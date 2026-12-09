"""
make_rotaug_dataset.py
======================
Training set of the rotation-augmentation baseline (train_rotaug.py).
"""

import os
import random
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from rotated_teacher import rotate_boxes_xyxy

random.seed(42)

RV        = os.path.abspath(os.environ.get("DATA_DIR", "data"))   # split lists in, rotated set out
SRC_LIST  = f"{RV}/new_train_05.txt"
OUT       = f"{RV}/NOMAD_rotaug_train"
ROT_ANGLES = [20, 40, 60, 80, 100]     # rotations added to every (always kept) original tile
ONE_RANDOM = True                       # True: 1 random rotation per tile; False: all 5

os.makedirs(f"{OUT}/images", exist_ok=True)
os.makedirs(f"{OUT}/labels", exist_ok=True)


def load_label_pixel(path, W, H):
    """YOLO 'cls cx cy bw bh' (normalised) -> (boxes [N, 4] xyxy in pixels, [cls])."""
    boxes, cls = [], []
    if os.path.exists(path):
        for p in map(str.split, open(path)):
            if len(p) >= 5:
                c = int(float(p[0]))
                cx, cy, bw, bh = map(float, p[1:5])
                boxes.append([(cx - bw / 2) * W, (cy - bh / 2) * H,
                              (cx + bw / 2) * W, (cy + bh / 2) * H])
                cls.append(c)
    return (torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))), cls


def main():
    out_list = []
    n_up = n_rot = n_skip = 0
    for line in open(SRC_LIST):
        img_path = line.strip()
        if not img_path:
            continue
        out_list.append(img_path)                  # the original tile, referenced
        n_up += 1
        # random.choice runs for every tile (seeded): the angles, hence the file names, are
        # the same on every run, so files already on disk can be skipped
        lbl_path = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        angs = [random.choice(ROT_ANGLES)] if ONE_RANDOM else ROT_ANGLES
        stem = Path(img_path).stem
        todo = []
        for ang in angs:
            out_img = f"{OUT}/images/{stem}_rot{ang}.jpg"
            out_lbl = f"{OUT}/labels/{stem}_rot{ang}.txt"
            out_list.append(out_img)
            if os.path.exists(out_img) and os.path.exists(out_lbl):
                n_skip += 1
            else:
                todo.append((ang, out_img, out_lbl))
        if todo:
            img = Image.open(img_path).convert("RGB")
            W, H = img.size
            boxes0, cls = load_label_pixel(lbl_path, W, H)
            for ang, out_img, out_lbl in todo:
                t = TF.rotate(TF.to_tensor(img), ang, interpolation=TF.InterpolationMode.BILINEAR,
                              fill=[114 / 255] * 3)
                TF.to_pil_image(t).save(out_img, quality=95)
                boxes = rotate_boxes_xyxy(boxes0, ang, (H, W)) if boxes0.numel() else boxes0
                with open(out_lbl, "w") as f:
                    for (x1, y1, x2, y2), c in zip(boxes.tolist(), cls):
                        f.write(f"{c} {((x1 + x2) / 2) / W:.6f} {((y1 + y2) / 2) / H:.6f} "
                                f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                n_rot += 1
        if n_up % 5000 == 0:
            print(f"  {n_up} tiles | generated {n_rot} | skipped(already done) {n_skip}")

    with open(f"{RV}/new_train_rotaug.txt", "w") as f:
        f.write("\n".join(out_list) + "\n")
    with open(f"{RV}/nomad_1class_rotaug.yaml", "w") as f:      # validation: original tiles
        f.write(f"path: {RV}\ntrain: new_train_rotaug.txt\nval: new_val_05.txt\n"
                f"nc: 1\nnames:\n  0: person\n")
    print(f"\ndone: {n_up} upright + {n_rot} newly rotated ({n_skip} already existed) "
          f"= {len(out_list)} train images")
    print(f"mode: {'1 random rotation/tile' if ONE_RANDOM else 'all 5 rotations/tile'}")
    print("wrote new_train_rotaug.txt and nomad_1class_rotaug.yaml")


if __name__ == "__main__":
    main()
