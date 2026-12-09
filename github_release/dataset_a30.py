"""NOMAD tiles for train_adapters.py: dataset, collate function and DataLoaders
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

FRAME_RE = re.compile(r"(Actor\d+_a\d+_f\d+)")   # frame id inside a tile name


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_orientation_lookup(path):
    """Frames that are missing are treated as upright."""
    lut = {}
    if path is None:
        return lut
    for parts in (line.split() for line in Path(path).read_text().splitlines()):
        m = FRAME_RE.search(parts[0]) if len(parts) >= 2 else None
        if m:
            try:
                lut[m.group(1)] = float(parts[1])
            except ValueError:
                pass
    return lut


def letterbox(img: Image.Image, size: int):
    """Resize keeping the aspect ratio, then pad with grey (114, 114, 114)"""
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    pad_left, pad_top = (size - nw) // 2, (size - nh) // 2
    out = Image.new("RGB", (size, size), (114, 114, 114))
    out.paste(img.resize((nw, nh), Image.BILINEAR), (pad_left, pad_top))
    return out, scale, pad_left, pad_top


class NOMADA30Dataset(Dataset):
    """YOLO-format NOMAD tiles."""

    def __init__(self, root: str | Path, split: str, img_size: int = 640,
                 angle_tag: Optional[str] = None,
                 extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
                 orient_labels: Optional[str] = None, return_orient: bool = False,
                 file_list: Optional[str] = None):
        self.root, self.split, self.img_size = Path(root), split, img_size
        self.angle_tag, self.extensions, self.file_list = angle_tag, extensions, file_list
        self.return_orient = return_orient
        self.orient_lut = load_orientation_lookup(orient_labels)
        self.images_dir = self.root / "images" / split
        self.labels_dir = self.root / "labels" / split
        if file_list is None:
            for kind, folder in (("Images", self.images_dir), ("Labels", self.labels_dir)):
                if not folder.exists():
                    raise FileNotFoundError(f"{kind} directory not found: {folder}\n"f"Expected: <root>/{kind.lower()}/{split}/")
        self.samples = self._collect_samples()
        if not self.samples:
            where = f" containing '_{angle_tag}_' in filename." if angle_tag else "."
            raise RuntimeError(f"No images found in '{self.images_dir}'" + where)

    def _collect_samples(self):
        """[(image path, label path or None)] from file_list, or from the images folder."""
        exts = self.extensions
        if self.file_list is not None:
            lines = (line.strip() for line in Path(self.file_list).read_text().splitlines())
            images = [p for p in map(Path, filter(None, lines)) if p.suffix.lower() in exts]
            labels = [Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
                      for p in images]
        else:
            tag = f"_{self.angle_tag}_" if self.angle_tag else None
            images = [p for p in sorted(self.images_dir.iterdir())
                      if p.suffix.lower() in exts and (tag is None or tag in p.name)]
            labels = [self.labels_dir / (p.stem + ".txt") for p in images]
        return [(p, lbl if lbl.exists() else None) for p, lbl in zip(images, labels)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label_path = self.samples[idx]
        m = FRAME_RE.search(img_path.name) if self.return_orient else None
        c = self.orient_lut.get(m.group(1), 0.0) if m else 0.0

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        if self.split == "train":
            img = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)(img)
        img, scale, pad_left, pad_top = letterbox(img, self.img_size)
        image = TF.to_tensor(img)

        boxes, labels = [], []
        if label_path is not None:
            with open(label_path) as f:
                for p in (line.split() for line in f):
                    if len(p) < 5:
                        continue
                    cls_id = int(float(p[0]))
                    cx, cy, bw, bh = (float(v) for v in p[1:5])
                    x1, y1 = (cx - bw / 2) * orig_w, (cy - bh / 2) * orig_h
                    x2, y2 = (cx + bw / 2) * orig_w, (cy + bh / 2) * orig_h
                    size = float(self.img_size)
                    boxes.append([max(0., x1 * scale + pad_left), max(0., y1 * scale + pad_top),
                                  min(size, x2 * scale + pad_left),
                                  min(size, y2 * scale + pad_top)])
                    labels.append(cls_id)
        boxes = (torch.tensor(boxes, dtype=torch.float32) if boxes
                 else torch.zeros((0, 4), dtype=torch.float32))
        labels = (torch.tensor(labels, dtype=torch.int64) if labels
                  else torch.zeros((0,), dtype=torch.int64))
        return (image, boxes, labels, float(c)) if self.return_orient else (image, boxes, labels)

    def describe(self) -> None:
        """Printing a summary of what was loaded."""
        actors = {p.name.split("_")[0] for p, _ in self.samples}
        labelled = sum(lp is not None for _, lp in self.samples)
        print(f"\n{type(self).__name__} [{self.split}]\n"
              f"  Root        : {self.root}\n"
              f"  Angle tag   : {self.angle_tag}\n"
              f"  Image size  : {self.img_size}x{self.img_size}\n"
              f"  Actors      : {len(actors)}  ({', '.join(sorted(actors)[:6])}"
              f"{'...' if len(actors) > 6 else ''})\n"
              f"  Total images: {len(self.samples)}\n"
              f"  With labels : {labelled}\n"
              f"  No labels   : {len(self.samples) - labelled}")


def collate_fn(batch):
    images, boxes, labels, *orient = zip(*batch)
    targets = {"boxes": list(boxes), "labels": list(labels)}
    if orient:
        targets["orient"] = torch.tensor(orient[0], dtype=torch.float32)
    return torch.stack(images, dim=0), targets


def build_dataloaders(root: str | Path, img_size: int = 640, angle_tag: Optional[str] = None,
                      batch_size: int = 4, num_workers: int = 4, seed=42,
                      orient_labels: Optional[str] = None,
                      train_file_list: Optional[str] = None,
                      val_file_list: Optional[str] = None):
    """Train and validation DataLoaders."""
    train_ds = NOMADA30Dataset(root, "train", img_size, angle_tag, orient_labels=orient_labels,
                               return_orient=orient_labels is not None, file_list=train_file_list)
    val_ds = NOMADA30Dataset(root, "validation", img_size, angle_tag, file_list=val_file_list)
    train_ds.describe()
    val_ds.describe()

    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn,
                  pin_memory=True, persistent_workers=num_workers > 0,
                  prefetch_factor=4 if num_workers > 0 else None)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True,
                              worker_init_fn=seed_worker, generator=g, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader
