"""
train_rotaug.py
===============
Rotation-augmentation baseline (second row of Table 2)
"""

import os

import quiet_logs  

from ultralytics import YOLO

PRETRAINED = "yolo26m.pt"                    
DATA_YAML  = "data/nomad_1class_rotaug.yaml"      
EPOCHS     = 50
DEVICE     = 0                               
BATCH      = 8
WORKERS    = 12

PROJECT = "runs/rotaug"
NAME    = "yolo26m_rotaug"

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
            degrees=0.0,        
            optimizer="SGD",    
            lr0=0.005,
            warmup_epochs=1.0, 
            cos_lr=True,
            project=PROJECT,
            name=NAME,
            exist_ok=True,      
        )

    metrics = model.val(data=DATA_YAML, imgsz=640)
    print(f"\n1-class val (rotation-augmented, discrete):  mAP50={metrics.box.map50:.4f}  "
          f"mAP50-95={metrics.box.map:.4f}  P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
