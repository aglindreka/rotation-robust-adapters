# Rotation-Robust Aerial Person Detection with Merged Per-Angle Adapters

Code for the paper

> Aglind Reka, Benoit Lagadec, Matthieu Saumard, Isabelle Manighetti, Eric Granger and François Brémond.
> **Rotation-Robust Aerial Person Detection with Merged Per-Angle Adapters.**
> International Conference on Computer Vision Theory and Applications (VISAPP), 2027.

Seen from a drone, a person can appear at any orientation in the image. We keep a YOLO26m
detector frozen and train six small low-rank adapters, one per angle (0°, 20°, …, 100°), on
rotated views of each training tile. Five slowly updated copies of the detector (EMA teachers),
one per rotated angle, pull the features of the original tile towards those they compute on the
rotated views. At the end the six adapters are averaged and folded into the detector's weights,
so the deployed model has the same architecture, size and inference cost as the original detector.

This repository contains the NOMAD detection experiments of the paper (Table 2).

## Results

NOMAD validation tiles, in %:

| Model | mAP@50 | mAP@50-95 | Script |
|---|---|---|---|
| Base detector (YOLO26m) | 66.1 | 42.8 | `train_base.py` |
| Rotation augmentation | 65.9 | 42.1 | `make_rotaug_dataset.py`, `train_rotaug.py` |
| Steerable CNN (C8, from scratch) | 61.8 | 38.3 | `train_steerable.py` |
| **Ours (merged adapters)** | **67.3** | **43.2** | `train_adapters.py` |

Ours is the mean over seeds 42, 1, 2 and 3 (standard deviation below 0.01).

## Files

| File | What it does |
|---|---|
| `train_adapters.py` | Trains the per-angle adapters with the EMA teachers and saves the merged detector. |
| `rotated_teacher.py` | Adapters (`MultiAngleLoRAConv2d`), EMA teachers, rotations and losses. |
| `dataset_a30.py` | NOMAD tile loader with the per-person orientation labels. |
| `train_base.py` | Base detector. |
| `make_rotaug_dataset.py`, `train_rotaug.py` | Rotation-augmentation baseline. |
| `e2_yolo.py`, `yolo26m-e2.yaml`, `train_steerable.py` | Steerable baseline (C8 backbone built with e2cnn). |
| `quiet_logs.py` | Turns off the Ultralytics progress bars in batch-job logs. |

## Installation

Tested with Python 3.9, PyTorch 2.8.0 (CUDA 12.8) and Ultralytics 8.4.21 on one NVIDIA H100.
Training the adapters at batch 16 needs more than 40 GB of GPU memory.

```bash
pip install -r requirements.txt
```

## Data

See [`data/README.md`](data/README.md): the NOMAD tiles, the split lists and the orientation
labels.

## Reproducing Table 2

Run every command from the repository root.

```bash
# 1. Base detector -> runs/detect/runs/base/yolo26m_base/weights/best.pt
python train_base.py

# 2. Rotation augmentation
python make_rotaug_dataset.py
python train_rotaug.py

# 3. Steerable baseline
python e2_yolo.py              # equivariance check of the backbone blocks
python train_steerable.py

# 4. Ours, on top of the base detector of step 1
python train_adapters.py                  # seed 42
SEED=1 python train_adapters.py           # then SEED=2 and SEED=3
```

`train_adapters.py` writes `runs/ours/rank4_ang6_cons0_cent30_lr1e-05_e50_seed42/weights/best.pt`,
a plain Ultralytics checkpoint with the averaged adapters folded into the weights:

```python
from ultralytics import YOLO

model = YOLO("runs/ours/rank4_ang6_cons0_cent30_lr1e-05_e50_seed42/weights/best.pt")
model.val(data="data/nomad_1class.yaml", imgsz=640)
```

Paths and settings can be changed with environment variables: `DATA_DIR` (default `data`),
`DATA_YAML` (`data/nomad_1class.yaml`), `BASE_CKPT` (the base detector of step 1),
`OUT_DIR` (`runs/ours`), `SEED` (`42`) and `MAX_EPOCHS` (`1`).

### Notes on the reported numbers

- **Ours is the model after one epoch.** The learning-rate and EMA schedules are set for 50 epochs
  (5 warm-up epochs up to 1e-5, cosine decay to 1e-6, EMA momentum from 0.999 to 0.9999), but
  validation mAP is highest after the first epoch, still in the warm-up (learning rate 2e-6), and
  decreases in the following epochs. `MAX_EPOCHS=1`, the default, stops there; `MAX_EPOCHS=50`
  runs the whole schedule.
- **Baselines.** Each row of Table 2 is the `best.pt` of its run (best validation fitness). Our
  base, rotation-augmentation and steerable runs were stopped by the cluster's time limit after
  36, 46 and 39 epochs of their 100-, 50- and 100-epoch schedules; running the same command again
  resumes a stopped run.

## Citation

```bibtex
@inproceedings{reka2027rotation,
  title     = {Rotation-Robust Aerial Person Detection with Merged Per-Angle Adapters},
  author    = {Reka, Aglind and Lagadec, Benoit and Saumard, Matthieu and Manighetti, Isabelle and Granger, Eric and Br{\'e}mond, Fran{\c{c}}ois},
  booktitle = {International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```
