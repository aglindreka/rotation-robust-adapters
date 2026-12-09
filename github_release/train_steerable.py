"""
train_steerable.py
==================
Steerable baseline (third row of Table 2)
"""
 
import e2_yolo  
 
from ultralytics import YOLO
 
DATA_YAML = "data/nomad_1class.yaml"
EPOCHS = 100    
                 
DEVICE = 0
BATCH = 8       
IMGSZ = 640
 
 
def main():
   
    err = e2_yolo.check_equivariance()
    if err > 0.05:
        raise SystemExit("Equivariance check failed -- fix field types first.")
 
    model = YOLO("yolo26m-e2.yaml")  
 
    model.train(
        data=DATA_YAML,
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        device=DEVICE,
        workers=12,
        pretrained=False,
        project="runs/steerable",
        name=f"e2cnn_c{e2_yolo.GROUP_ORDER}_scratch",
       
        exist_ok=True,
        
        resume=False,
        amp=False,
    )
 
   
    best = (f"runs/detect/runs/steerable/"
            f"e2cnn_c{e2_yolo.GROUP_ORDER}_scratch/weights/best.pt")
    m = e2_yolo.load_e2_model(best).val(data=DATA_YAML, imgsz=IMGSZ)
    print(f"\ne2cnn C{e2_yolo.GROUP_ORDER} baseline:  "
          f"mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}  "
          f"P={m.box.mp:.4f}  R={m.box.mr:.4f}")
 
 
if __name__ == "__main__":
    main()
