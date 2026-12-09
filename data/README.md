# Data

The scripts look for these files in `data/` (run them from the repository root):

| File | Content |
|---|---|
| `nomad_1class.yaml` | Ultralytics dataset file (provided). |
| `new_train_05.txt`, `new_val_05.txt` | Training and validation split: one tile image path per line (absolute, or relative to the repository root). |
| `rotation_labels_train.txt` | Orientation of the person in each training frame, used only for training. |

The split lists and orientation labels used in the paper are included. The lists expect the
tiles in `data/NOMAD_tiled_05/images/train/` and `data/NOMAD_tiled_05/images/validation/`,
with the labels in the matching `labels/` folders.

`make_rotaug_dataset.py` also writes `NOMAD_rotaug_train/`, `new_train_rotaug.txt` and
`nomad_1class_rotaug.yaml` here.


The paper uses 640×640 tiles cut from the video frames at their native resolution, from all
altitudes (10–90 m), with one class (person), split by actor: 81 actors for training and 19 for
validation.

- Tile names follow the pattern `Actor003_Actor003_a90_f0124__x512_y512.jpg`: actor, altitude in
  metres (`a90`), frame number (`f0124`) and the tile's pixel offset in the frame.
- Labels are in YOLO format (`class cx cy w h`, normalised, class 0 = person), at the same path as
  the image with `/images/` replaced by `/labels/` and the extension changed to `.txt`.

## Orientation labels

`rotation_labels_train.txt` has one line per training frame: the file name, then the orientation of
the person in the image, in degrees (0 = upright). Every video follows a single actor, so all tiles
cut from a frame share that frame's orientation; tiles are matched to their frame through the
`ActorXXX_aYY_fZZZZ` part of their name.

The orientations were estimated from SAM 2 masks and YOLOv8-pose keypoints, and checked by hand at
70 and 90 m (Sec. 5.1 of the paper). They are used only at training time; evaluation never uses them.
