# train_adapters.py -- per-angle LoRA adapters with EMA teachers (Sec. 4 of the paper).
from __future__ import annotations
 
import torch
import torch.nn as nn
from ultralytics import YOLO
 
from rotated_teacher import (
    DistillConfig,
    build_yolo_student,
    MultiAngleDistillYOLO,
    angle_to_name,
    set_active_angle_adapter,
    count_multiangle_lora_params,
)
from dataset_a30 import build_dataloaders
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from rotated_teacher import MultiAngleLoRAConv2d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import numpy as np
import os
import io
import contextlib



 
# ============================================================
# Validation helpers
# ============================================================

DATA_YAML = os.environ.get("DATA_YAML", "data/nomad_1class.yaml")


def _quiet_val(yolo_model, **kwargs):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return yolo_model.val(**kwargs)
    except Exception:
        print(buf.getvalue()[-3000:])       # show the tail of what val printed
        raise


@torch.no_grad()
def build_merged_clean(student, checkpoint_path):
    """Return a clean YOLO(base) with the DEPLOYABLE weights merged in — the
    EQUAL average over ALL 6 adapters (a0 counts the same as each rotated one),
    i.e. Eq. (12) of the paper:
        W = W_base + scale * mean(delta_a0, delta_a20, .., delta_a100)
    Works on a deepcopy of `student`, so the training model is never modified.
    The result is a plain YOLO (no LoRA) -> loadable directly with YOLO(path)."""
    import copy as cp
    student._features.clear()
    ts = cp.deepcopy(student)
    for m in ts.inner.modules():
        if isinstance(m, MultiAngleLoRAConv2d):
            allangs = m.angle_names                                     # a0 .. a100 (all 6)
            md = sum(m.delta_weight(a) for a in allangs) / len(allangs) # equal avg, 1/6 each
            m.base.weight.data += md * m.scale

    clean = YOLO(checkpoint_path)
    state = clean.model.state_dict()
    for name, param in ts.inner.named_parameters():
        clean_name = name.replace(".base.", ".")
        if clean_name in state:
            state[clean_name].copy_(param.data)
    for name, buf in ts.inner.named_buffers():
        clean_name = name.replace(".base.", ".")
        if clean_name in state:
            state[clean_name].copy_(buf.data)
    clean.model.load_state_dict(state)
    del ts
    return clean


@torch.no_grad()
def save_deploy(student, checkpoint_path, out_path):
    """Save the merged equal-average (all 6 adapters) model as a self-contained, loadable .pt:
    the base checkpoint dict with the merged model swapped in, so YOLO(out_path)
    reopens it directly. This is the deployable deliverable (not for resuming)."""
    clean = build_merged_clean(student, checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt["model"]     = clean.model.float().cpu()
    ckpt["ema"]       = None
    ckpt["optimizer"] = None
    torch.save(ckpt, out_path)
    del clean
    torch.cuda.empty_cache()
    return out_path


@torch.no_grad()
def ultralytics_val(model, checkpoint_path, device):
    """Official YOLO26 validation of the DEPLOYABLE model (equal average over all
    6 adapters, Eq. (12)), merged into a clean copy of the base.
    The training model is never modified."""
    clean = build_merged_clean(model.student, checkpoint_path)
    r = _quiet_val(clean, data=DATA_YAML, imgsz=640, device=device,
                   verbose=False, plots=False)
    metrics = {
        "mAP50":     float(r.box.map50),
        "mAP50-95":  float(r.box.map),
        "precision": float(r.box.mp),
        "recall":    float(r.box.mr),
    }
    del clean
    torch.cuda.empty_cache()
    return metrics


@torch.no_grad()
def _run_validation(model, val_loader, device) -> dict:
    

    model.student.inner.eval()
    for teacher in model.teachers:
        teacher.model.inner.eval()

    try:
        metric = MeanAveragePrecision(iou_type="bbox")

        for images, targets in val_loader:
            images = images.to(device)
            # Validate using the reference angle adapter.
            set_active_angle_adapter(model.student.inner, angle_to_name(model.cfg.angles_deg[0]))

            preds_raw = model.student.inner(images)

            if isinstance(preds_raw, dict):
                preds_raw = preds_raw.get("one2one", list(preds_raw.values())[0])
            while isinstance(preds_raw, (list, tuple)):
                preds_raw = preds_raw[0]
            

            B = images.shape[0]
            for i in range(B):
                pred = preds_raw[i]
                mask = (pred[:, 4] > 0.001) & (pred[:, 5].long() == 0)
                pred = pred[mask]

                pred_dict = {
                    "boxes":  pred[:, :4],
                    "scores": pred[:, 4],
                    "labels": pred[:, 5].long(),
                }
                target_dict = {
                    "boxes":  targets["boxes"][i].to(device),
                    "labels": targets["labels"][i].to(device),
                }
                metric.update([pred_dict], [target_dict])

        results = metric.compute()
        return {
            "mAP50-95": float(results["map"]),
            "mAP50":    float(results["map_50"]),
            "recall":   float(results["mar_100"]),
        }

    finally:
        # Always runs — restores train mode even if validation crashed
        model.student.inner.train()
        for m in model.student.inner.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
 
 
#####################################################################################################################################################
#                                                           In Case We Want To Save The Predictions   
# ###################################################################################################################################################     
@torch.no_grad()
def _save_predictions(model, val_loader, device, epoch, num_images=100):
    """
    Save predictions from student and all teachers side by side.
    Each row: one image × N columns: ground truth | student | teacher_10 | teacher_20
    """
    model.student.inner.eval()
    for teacher in model.teachers:
        teacher.model.inner.eval()

    set_active_angle_adapter(
        model.student.inner,
        angle_to_name(model.cfg.angles_deg[0])
    )

    all_imgs, all_gt, all_student_preds = [], [], []
    all_teacher_preds = [[] for _ in model.teachers]

    try:
        images_seen = 0
        for images, targets in val_loader:
            images = images.to(device)

            # student forward — eval mode → post-NMS [B, 300, 6]
            preds_raw = model.student.inner(images)
            if isinstance(preds_raw, dict):
                preds_raw = preds_raw.get("one2one", list(preds_raw.values())[0])
            while isinstance(preds_raw, (list, tuple)):
                preds_raw = preds_raw[0]

            # teacher forwards — eval mode → post-NMS [B, 300, 6]
            teacher_preds_raw = []
            for teacher in model.teachers:
                set_active_angle_adapter(teacher.model.inner, teacher.angle_name)
                teacher.model.inner.eval()
                tp = teacher.model.inner(images)
                if isinstance(tp, dict):
                    tp = tp.get("one2one", list(tp.values())[0])
                while isinstance(tp, (list, tuple)):
                    tp = tp[0]
                teacher_preds_raw.append(tp)

            for i in range(images.shape[0]):
                if images_seen >= num_images:
                    break

                img = images[i].cpu().permute(1, 2, 0).numpy()
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                all_imgs.append(img)
                all_gt.append(targets["boxes"][i])

                pred_s = preds_raw[i]
                mask_s = (pred_s[:, 4] > 0.25) & (pred_s[:, 5].long() == 0)
                all_student_preds.append(pred_s[mask_s].cpu())

                for t_idx, tp_raw in enumerate(teacher_preds_raw):
                    pred_t = tp_raw[i]
                    mask_t = (pred_t[:, 4] > 0.25) & (pred_t[:, 5].long() == 0)
                    all_teacher_preds[t_idx].append(pred_t[mask_t].cpu())

                images_seen += 1

            if images_seen >= num_images:
                break

        n_teachers = len(model.teachers)
        n_cols = 2 + n_teachers
        n_rows = len(all_imgs)

        col_titles = (
            ["Ground truth", "Student (a0°)"]
            + [f"Teacher {model.angle_names[i+1]}" for i in range(n_teachers)]
        )
        # enough colors for any number of columns
        col_colors = ["lime", "red", "dodgerblue", "orange", "purple", "pink"]

        print(f"  Saving predictions for {n_rows} images ({n_cols} columns each)...")

        batch_size = 20
        n_files = (n_rows + batch_size - 1) // batch_size

        for file_idx in range(n_files):
            start = file_idx * batch_size
            end = min(start + batch_size, n_rows)
            batch_n = end - start

            fig, axes = plt.subplots(
                batch_n, n_cols,
                figsize=(n_cols * 4, batch_n * 4)
            )

            if batch_n == 1:
                axes = axes[None, :]

            for col, title in enumerate(col_titles):
                axes[0][col].set_title(
                    title, fontsize=10,
                    color=col_colors[col], pad=4
                )

            for row_idx in range(batch_n):
                img_idx = start + row_idx
                img = all_imgs[img_idx]

                for col in range(n_cols):
                    ax = axes[row_idx][col]
                    ax.imshow(img)
                    ax.axis("off")
                    color = col_colors[col]

                    if col == 0:
                        boxes = all_gt[img_idx]
                        for box in boxes:
                            x1, y1, x2, y2 = box.tolist()
                            ax.add_patch(patches.Rectangle(
                                (x1, y1), x2-x1, y2-y1,
                                linewidth=1.5, edgecolor=color, facecolor='none'
                            ))
                        ax.set_ylabel(
                            f"#{img_idx+1}", fontsize=8,
                            rotation=0, labelpad=30, va='center'
                        )

                    elif col == 1:
                        preds = all_student_preds[img_idx]
                        for box in preds:
                            x1, y1, x2, y2, conf, _ = box.tolist()
                            ax.add_patch(patches.Rectangle(
                                (x1, y1), x2-x1, y2-y1,
                                linewidth=1.5, edgecolor=color, facecolor='none'
                            ))
                            ax.text(
                                x1, max(y1-3, 0), f"{conf:.2f}",
                                color=color, fontsize=6,
                                bbox=dict(facecolor='white', alpha=0.4, pad=0)
                            )

                    else:
                        t_idx = col - 2
                        preds = all_teacher_preds[t_idx][img_idx]
                        for box in preds:
                            x1, y1, x2, y2, conf, _ = box.tolist()
                            ax.add_patch(patches.Rectangle(
                                (x1, y1), x2-x1, y2-y1,
                                linewidth=1.5, edgecolor=color, facecolor='none'
                            ))
                            ax.text(
                                x1, max(y1-3, 0), f"{conf:.2f}",
                                color=color, fontsize=6,
                                bbox=dict(facecolor='white', alpha=0.4, pad=0)
                            )

            plt.tight_layout(pad=0.5)
            save_path = f"predictions_epoch{epoch:03d}_batch{file_idx+1}.png"
            plt.savefig(save_path, bbox_inches='tight', dpi=80)
            plt.close()
            print(f" Saved: {save_path} (images {start+1}–{end})")

        print(f"  Done — {n_files} files saved for epoch {epoch}")

    finally:
        # always restore modes even if an error occurs
        model.student.inner.train()
        for teacher in model.teachers:
            teacher.model.inner.eval()



# ============================================================
# Training loop
# ============================================================
 
def train(
    # Base detector trained by train_base.py (SGD, lr0=0.005, one warm-up epoch,
    # cosine schedule, batch 8), the same recipe as the rotation-augmentation
    # baseline. Override with the BASE_CKPT environment variable.
    checkpoint_path: str = os.environ.get(
        "BASE_CKPT", "runs/detect/runs/base/yolo26m_base/weights/best.pt"),
    data_root: str = os.environ.get("NOMAD_ROOT", "data/NOMAD_tiled_05"),
) -> None:
    SEED = int(os.environ.get("SEED", "42"))          # the paper reports seeds 42, 1, 2 and 3
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed set to {SEED} — results reproducible ✅")
 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
 
    # ── Config ────────────────────────────────────────────────────────────────
    cfg = DistillConfig(
        num_angles=6,                 # a0 + 5 teachers: a20 a40 a60 a80 a100
                                      # SAME angle set as the rotation-augmentation
                                      # baseline {0,20,40,60,80,100} -> comparable
        angle_step_deg=20.0,
        lambda_cons=0,
        lambda_centroid=30,
        use_lora=True,
        lora_rank=4,
        lora_alpha=4.0,               # scale = alpha/rank = 1.0
        total_epochs=50,              # length of the LR / EMA schedule (warm-up = 10%).
                                      # Validation mAP peaks after the first epoch;
                                      # MAX_EPOCHS (default 1) stops training there,
                                      # which gives the model reported in the paper.
        feature_keys=("layer_16", "layer_19", "layer_22"),
        lora_target_names=(
        "model.8", "model.9", "model.10", "model.22" ,),
        use_orient_targets=True,      # rotate each tile by (angle - c) using the labels
        rot_sign=1.0,                 # verified: +rotation moves the label +
    )
 
    IMG_SIZE    = 640
    BATCH_SIZE  = 16
    NUM_WORKERS = 12
 
    # ── DataLoaders ───────────────────────────────────────────────────────────
    RV = os.environ.get("DATA_DIR", "data")   # split lists + orientation labels (data/README.md)
    train_loader, val_loader = build_dataloaders(
        root=data_root, img_size=IMG_SIZE, angle_tag=None,
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED,
        orient_labels=f"{RV}/rotation_labels_train.txt",
        train_file_list=f"{RV}/new_train_05.txt",   # new-split train (same as the yaml)
        val_file_list=f"{RV}/new_val_05.txt",       # new-split val (same as the yaml)
    )
 
    # ── Student ───────────────────────────────────────────────────────────────
    student = build_yolo_student(checkpoint_path, cfg=cfg).to(device)
    
    print("save:", student.inner.save)
    for i, layer in enumerate(student.inner.model):
        print(i, type(layer).__name__)
    # print(student.inner)   # uncomment for the full nested architecture



    for name, p in student.inner.named_parameters():
        if ".A." not in name and ".B." not in name:
            p.requires_grad = False
    
    
    
    
    # ── Distillation model ────────────────────────────────────────────────────
    model = MultiAngleDistillYOLO(student, cfg).to(device)
    


    # ── CHECK 4 — put it here ─────────────────────────────────────────────────
    

    print("\n=== CHECK 4: Validation Pipeline ===")
    val_images, val_targets = next(iter(val_loader))
    for i, (boxes, labels) in enumerate(zip(val_targets["boxes"], val_targets["labels"])):
        assert boxes.numel() == 0 or boxes.max() <= IMG_SIZE, \
            f"Box coords exceed image size in sample {i}"
        assert boxes.numel() == 0 or boxes.min() >= 0, \
            f"Negative box coords in sample {i}"
        assert (labels >= 0).all(), \
            f"Bad label id: {labels.unique()}"   # 5-class altitude data -> labels 0..4, not all 0
        if boxes.numel():
            print(f"  Sample {i}: {len(labels)} persons  "
                  f"box_range=[{boxes.min():.1f}, {boxes.max():.1f}]  ✅")
        else:
            print(f"  Sample {i}: background tile (0 persons)  ✅")

    img = val_images[0].permute(1, 2, 0).cpu().numpy()
    boxes = val_targets["boxes"][0]
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(img)
    for box in boxes:
        x1, y1, x2, y2 = box.tolist()
        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)
    ax.set_title(f"Validation — {len(boxes)} persons (green boxes)")
    plt.savefig("check4_validation_boxes.png", bbox_inches='tight')
    print("  Saved check4_validation_boxes.png — open and verify boxes on persons")
    print("=====================================\n")
    # ─────────────────────────────────────────────────────────────────────────

    # ── Optimizer ─────────────────────────────────────────────────────────────

    print("Trainable params:",
      sum(p.numel() for p in model.student.parameters() if p.requires_grad))

    print("Frozen params:",
      sum(p.numel() for p in model.student.parameters() if not p.requires_grad))
    
    print("Student param example:", next(model.student.parameters()).requires_grad)
    print("Teacher param example:", next(model.teachers[0].parameters()).requires_grad)
    print("Student multi-angle LoRA params:", count_multiangle_lora_params(model.student))
    # ── Optimizer ─────────────────────────────────────────────────────────────
    trainable = [p for p in model.student.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
    LR = 1e-5                     # gentle LR
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
 
    base_lr = optimizer.param_groups[0]['lr']
    eta_min = 1e-6
    warmup_epochs = max(1, int(0.1 * cfg.total_epochs))     # 10% warmup
    decay_epochs  = max(1, cfg.total_epochs - warmup_epochs)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs               # linear warmup 0 -> 1
        t = (epoch - warmup_epochs) / decay_epochs           # 0 -> 1 over the rest
        cosine = 0.5 * (1 + np.cos(np.pi * t))
        return (eta_min / base_lr) + (1 - eta_min / base_lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    best_checkpoints = []

    run_name = (f"rank{cfg.lora_rank}_ang{cfg.num_angles}"
                f"_cons{cfg.lambda_cons}_cent{cfg.lambda_centroid}"
                f"_lr{LR}_e{cfg.total_epochs}_seed{SEED}")
    save_dir = os.path.join(os.environ.get("OUT_DIR", "runs/ours"), run_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"  Run dir: {save_dir}")

    resume_path = os.path.join(save_dir, "resume_last.pt")
    start_epoch = 0
    best_map = 0.0
    if os.path.exists(resume_path):
        last_done, best_map, best_checkpoints = load_resume_ckpt(
            resume_path, model, optimizer, scheduler, device)
        start_epoch = last_done + 1
        print(f"↻ Resuming from {resume_path}: epoch {start_epoch}, best mAP50={best_map:.4f}")
    else:
        print("No resume checkpoint — starting fresh.")


    print("\n=== Delta norm check before baseline ===")
    for name, m in student.inner.named_modules():
        if isinstance(m, MultiAngleLoRAConv2d):
            base_norm = m.base.weight.norm().item()
            for ang in m.angle_names:
                delta_norm = m.delta_weight(ang).norm().item()
                ratio = delta_norm / base_norm * 100
                print(f"  {name} [{ang}] delta={delta_norm:.6f}  base={base_norm:.6f}  ratio={ratio:.2f}%")
            break
    print("========================================\n")

    print("=== BASELINE (Ultralytics val of merged untrained model) ===")
    # This doubles as the merge sanity check: adapters start at zero, so this
    # must reproduce the base checkpoint's own validation (66.1 mAP@50 on the NOMAD validation tiles).
    baseline = ultralytics_val(model, checkpoint_path, device)
    print(f"Baseline mAP50={baseline['mAP50']:.4f}  "
          f"mAP50-95={baseline['mAP50-95']:.4f}  "
          f"P={baseline['precision']:.4f}  R={baseline['recall']:.4f}\n")

    # ── Training loop ─────────────────────────────────────────────────────────
    # Stop after MAX_EPOCHS epochs (default 1: the model reported in the paper);
    # total_epochs stays 50 so that the warm-up and EMA schedules are the paper's.
    MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", "1"))
    for epoch in range(start_epoch, min(cfg.total_epochs, MAX_EPOCHS)):
 
        # Student trains. Teachers must stay in eval every epoch.
        # Never call model.train() — it flips teachers to train mode too.
        model.student.inner.train()
        for teacher in model.teachers:
            teacher.model.inner.eval()
        for m in model.student.inner.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
        epoch_stats = {
            "loss_total": 0., "loss_sup": 0.,
            "loss_cons":  0., "loss_centroid": 0.,
        }
        n_batches = 0
        
        
        for images, targets in train_loader:
            images = images.to(device)
            targets = {
                "boxes":  [b.to(device) for b in targets["boxes"]],
                "labels": [l.to(device) for l in targets["labels"]],
                "orient": targets["orient"],          
            }
 
            optimizer.zero_grad(set_to_none=True)
            loss, stats = model.forward_train(images, targets, epoch)
            loss.backward() 
            
 
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
            optimizer.step()
            model.update_teachers(epoch)
            
 
            for k in epoch_stats:
                epoch_stats[k] += stats[k]
            n_batches += 1
            
            
        scheduler.step()
        if epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  LR at epoch {epoch}: {current_lr:.2e}")

         # ── CHECK 2 & 3 — run every 10 epochs ────────────────────────────────
        if epoch % 10 == 0:
            

            # CHECK 2 — adapters are diverging
            print(f"\n=== CHECK 2: Adapter Divergence (epoch {epoch}) ===")
            for name, m in model.student.inner.named_modules():
                if isinstance(m, MultiAngleLoRAConv2d):
                    d = {ang: round(m.delta_weight(ang).norm().item(), 6)
                        for ang in model.angle_names}   # ← uses actual angles
                    print(f"  " + "  ".join(f"{k}={v}" for k,v in d.items()))
                    break  # one layer is enough
            print("=================================================\n")

            # CHECK 3 — EMA is angle-specific
            print(f"=== CHECK 3: EMA Angle-Specificity (epoch {epoch}) ===")
            for teacher in model.teachers[:2]:
                angle_name = teacher.angle_name
                other_name = next(n for n in model.angle_names if n != angle_name)
                for name, m in teacher.model.inner.named_modules():
                    if isinstance(m, MultiAngleLoRAConv2d):
                        own   = round(m.delta_weight(angle_name).norm().item(), 6)
                        other = round(m.delta_weight(other_name).norm().item(), 6)
                        status = "✅ different" if own != other else "⚠️ same — bug"
                        print(f"  Teacher {angle_name}: "
                              f"own={own}  other={other}  {status}")
                        break

            # Verify base weights are identical across all teachers
            base_vals = []
            for t in model.teachers:
                for name, m in t.model.inner.named_modules():
                    if isinstance(m, MultiAngleLoRAConv2d):
                        base_vals.append(round(m.base.weight.mean().item(), 8))
                        break
            all_equal = len(set(base_vals)) == 1
            print(f"\n  Base weights across teachers: {base_vals}")
            print(f"  All equal: {all_equal}  {'✅' if all_equal else '🔴 BUG — EMA broken'}")
            print("=================================================\n")
 
        # Log losses every epoch; official Ultralytics validation every 3 epochs
        for k in epoch_stats:
            epoch_stats[k] /= max(n_batches, 1)
        # _save_predictions(model, val_loader, device, epoch, num_images=100)
        print(
            f"Epoch {epoch:03d} | "
            f"train={epoch_stats['loss_total']:.4f}  "
            f"sup={epoch_stats['loss_sup']:.4f}  "
            f"cons={epoch_stats['loss_cons']:.4f}  "
            f"cent={epoch_stats['loss_centroid']:.4f}"
        )
        if True:   # validate every epoch
            val_metrics = ultralytics_val(model, checkpoint_path, device)
            print(f"  [YOLO val] mAP50={val_metrics['mAP50']:.4f}  "
                  f"mAP50-95={val_metrics['mAP50-95']:.4f}  "
                  f"P={val_metrics['precision']:.4f}  "
                  f"R={val_metrics['recall']:.4f}")
            wdir = os.path.join(save_dir, "weights")
            os.makedirs(wdir, exist_ok=True)
            fitness = 0.1 * val_metrics["mAP50"] + 0.9 * val_metrics["mAP50-95"]
            save_deploy(model.student, checkpoint_path, os.path.join(wdir, "last.pt"))
            torch.save(model.student.inner.state_dict(),
                       os.path.join(wdir, "last_adapters.pt"))          # raw student (all adapters)
            print(f"  fitness={fitness:.4f}  -> weights/last.pt")
            if fitness > best_map:
                best_map = fitness
                save_deploy(model.student, checkpoint_path, os.path.join(wdir, "best.pt"))
                ckpt_path = os.path.join(wdir, "best_adapters.pt")
                torch.save(model.student.inner.state_dict(), ckpt_path)
                best_checkpoints[:] = [(epoch, best_map, ckpt_path)]
                print(f"  ★ New best fitness={best_map:.4f} (epoch {epoch}) -> weights/best.pt")
        save_resume_ckpt(resume_path, model, optimizer, scheduler,
                         epoch, best_map, best_checkpoints)
 
 


    wdir = os.path.join(save_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    torch.save(model.student.inner.state_dict(), os.path.join(wdir, "last_adapters.pt"))
    save_deploy(model.student, checkpoint_path, os.path.join(wdir, "last.pt"))
    print(f"\nFinal deployable -> {os.path.join(wdir, 'last.pt')}")
    print(f"Best (upright fitness) -> {os.path.join(wdir, 'best.pt')}")

    # ── Load best weights and merge LoRA ──────────────────────────────────
    print("\n=== Validating all best checkpoints ===")
    for epoch_num, custom_map, ckpt_path in best_checkpoints:
        if not os.path.exists(ckpt_path):
            print(f"  [skip] checkpoint no longer on disk: {ckpt_path}")
            continue
        model.student.inner.load_state_dict(torch.load(ckpt_path))
        set_active_angle_adapter(model.student.inner, "a0")

        for m in model.student.inner.modules():
            if isinstance(m, MultiAngleLoRAConv2d):
                allangs = m.angle_names                                     # a0 .. a100 (all 6)
                md = sum(m.delta_weight(a) for a in allangs) / len(allangs) # equal avg, 1/6 each
                m.base.weight.data += md * m.scale

        clean_model = YOLO(checkpoint_path)
        clean_state = clean_model.model.state_dict()
        for name, param in model.student.inner.named_parameters():
            clean_name = name.replace(".base.", ".")
            if clean_name in clean_state:
                clean_state[clean_name].copy_(param.data)
        for name, buf in model.student.inner.named_buffers():
            clean_name = name.replace(".base.", ".")
            if clean_name in clean_state:
                clean_state[clean_name].copy_(buf.data)
        clean_model.model.load_state_dict(clean_state)
        
        r = _quiet_val(clean_model,
                       data=DATA_YAML,
                       imgsz=640, device=device, verbose=False)
        print('#######################################################################################################')
        print('checkpoint path: ', ckpt_path)
        print(f"  Epoch {epoch_num:03d} | custom={custom_map:.4f} | YOLO={r.box.map50:.4f} | mAP50-95={r.box.map:.4f}")
        print('#######################################################################################################')
        del clean_model
        
        # Reload original weights for next checkpoint (merge modified base weights)
        model.student.inner.load_state_dict(torch.load(ckpt_path))
    
    print("=======================================")

def save_resume_ckpt(path, model, optimizer, scheduler, epoch, best_map, best_checkpoints):
    """Everything needed to continue distillation after a kill."""
    tmp_path = path + ".tmp"
    torch.save({
        "epoch": epoch,                                        # last COMPLETED epoch
        "student":  model.student.inner.state_dict(),
        "teachers": [t.model.inner.state_dict() for t in model.teachers],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_map": best_map,
        "best_checkpoints": best_checkpoints,
    }, tmp_path)
    os.replace(tmp_path, path)   

def load_resume_ckpt(path, model, optimizer, scheduler, device):
    # weights_only=False: our own trusted checkpoint; scheduler state contains a
    # numpy scalar (np.cos in lr_lambda) that torch>=2.6 rejects by default
    ckpt = torch.load(path, map_location=device, weights_only=False)
    assert len(ckpt["teachers"]) == len(model.teachers), \
        f"Resume mismatch: ckpt has {len(ckpt['teachers'])} teachers, model has {len(model.teachers)} — different num_angles?"
    model.student.inner.load_state_dict(ckpt["student"])
    for t, sd in zip(model.teachers, ckpt["teachers"]):
        t.model.inner.load_state_dict(sd)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best_map"], ckpt["best_checkpoints"]

# ============================================================
 
if __name__ == "__main__":
    train()