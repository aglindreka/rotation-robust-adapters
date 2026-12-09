"""
train_base.py
=============
Base detector (first row of Table 2): YOLO26m, COCO-pretrained, fine-tuned on
the original NOMAD tiles with SGD (lr0=0.005, one warm-up epoch, cosine
schedule), batch 8, 640x640 images, 100-epoch schedule.
"""

import os

import quiet_logs  

from ultralytics import YOLO

PRETRAINED = "yolo26m.pt"                    
DATA_YAML  = "data/nomad_1class.yaml"       
EPOCHS     = 100
DEVICE     = 0                               
BATCH      = 8                               
WORKERS    = 12

PROJECT = "runs/base"
NAME    = "yolo26m_base"

LAST    = f"runs/detect/{PROJECT}/{NAME}/weights/last.pt"


def main():
    if os.path.exists(LAST):
       
        print(f"resuming from {LAST}")
        model = YOLO(LAST)
        model.train(resume=True)
    else:
        print("no checkpoint found -- starting fresh")
        model = YOLO(PRETRAINED)
        model.train(
            data=DATA_YAML,
            imgsz=640,
            epochs=EPOCHS,
            batch=BATCH,
            device=DEVICE,
            workers=WORKERS,
            optimizer="SGD",   
            lr0=0.005,
            warmup_epochs=1.0,
            cos_lr=True,
            project=PROJECT,
            name=NAME,
            exist_ok=True,     
        )

    metrics = model.val(data=DATA_YAML, imgsz=640)
    print(f"\nBase detector:  mAP50={metrics.box.map50:.4f}  "
          f"mAP50-95={metrics.box.map:.4f}  P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
