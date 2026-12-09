
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect
from ultralytics.utils import IterableSimpleNamespace
import matplotlib.pyplot as plt
import torch

try:
    from ultralytics.nn.modules.head import Detect26
except ImportError:
    Detect26 = None  

DETECT_TYPES = (Detect,) if Detect26 is None else (Detect, Detect26)


# ============================================================
# Config
# ============================================================
@dataclass
class DistillConfig:
    num_angles: int = 3            # 0, 10, 20, ... deg
    angle_step_deg: float = 10.0
    ema_start: float = 0.999
    ema_end: float = 0.9999
    total_epochs: int = 300

    lambda_cons: float = 1
    lambda_centroid: float = 1
    temperature: float = 2.0

    use_lora: bool = True
    lora_rank: int = 4
    lora_alpha: float = 1.0

    # Label-aware rotation: rotate each image by (angle - c) so the person lands on
    # the teacher's angle (c from rotation_labels; 0 = upright -> rotate full angle).
    # rot_sign flips to -1 if +rotation moves the label the other way.
    # use_orient_targets=False falls back to the old fixed-angle rotation.
    use_orient_targets: bool = True
    rot_sign: float = 1.0

    feature_key: str = "layer_16"
    feature_keys: Tuple[str, ...] = ("layer_16", "layer_19", "layer_22")


    lora_target_names: Tuple[str, ...] = ("model.8", "model.9", "model.10", "model.22",)

    @property
    def angles_deg(self) -> List[float]:
        return [k * self.angle_step_deg for k in range(self.num_angles)]


# ============================================================
# Rotation utilities
# ============================================================

def rotate_batch(images: torch.Tensor, angle_deg: float) -> torch.Tensor:
    return torch.stack([
        TF.rotate(img, angle=angle_deg,
                  interpolation=TF.InterpolationMode.BILINEAR,
                  fill=[114 / 255] * 3)
        for img in images
    ])


def rotate_batch_per_image(images: torch.Tensor, angles_deg) -> torch.Tensor:
    """Rotate each image in the batch by its OWN angle (list/tensor of B angles)."""
    return torch.stack([
        TF.rotate(img, angle=float(a),
                  interpolation=TF.InterpolationMode.BILINEAR,
                  fill=[114 / 255] * 3)
        for img, a in zip(images, angles_deg)
    ])


def rotate_boxes_xyxy(
    boxes: torch.Tensor,
    angle_deg: float,
    image_hw: Tuple[int, int],
) -> torch.Tensor:
    """
    Rotate bounding boxes (xyxy pixel coords) around the image center.
    Axis-aligned re-boxing of rotated corners.
    Replace with OBB-native rotation if your repo supports it.

    boxes  : [N, 4] xyxy
    returns: [N, 4] xyxy, clamped to image bounds
    """
    if boxes.numel() == 0:
        return boxes

    h, w = image_hw
    cx, cy = w / 2.0, h / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)

    corners = torch.stack([
        torch.stack([boxes[:, 0], boxes[:, 1]], dim=1),
        torch.stack([boxes[:, 2], boxes[:, 1]], dim=1),
        torch.stack([boxes[:, 2], boxes[:, 3]], dim=1),
        torch.stack([boxes[:, 0], boxes[:, 3]], dim=1),
    ], dim=1)  # [N, 4, 2]

    corners[..., 0] -= cx
    corners[..., 1] -= cy
    x, y = corners[..., 0], corners[..., 1]
    xr = c * x + s * y + cx
    yr = -s * x + c * y + cy

    return torch.stack([
        xr.min(dim=1).values.clamp(0, w - 1),
        yr.min(dim=1).values.clamp(0, h - 1),
        xr.max(dim=1).values.clamp(0, w - 1),
        yr.max(dim=1).values.clamp(0, h - 1),
    ], dim=1)


# ============================================================
# LoRA (per-angle adapters)
# ============================================================

def angle_to_name(angle_deg: float) -> str:
    return f"a{int(round(angle_deg))}"

#Original Convolution + scale + A*B
class MultiAngleLoRAConv2d(nn.Module):
    """
    Shared frozen Conv2d + one low-rank adapter per angle.

    Effective weight for the active angle k:
        W_eff = W_base + scale * Delta_k
    """
    def __init__(
        self,
        conv: nn.Conv2d,
        angle_names: List[str],
        rank: int = 4,
        alpha: float = 1.0,
    ):
        super().__init__()
        assert isinstance(conv, nn.Conv2d)

        self.base = conv
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)

        out_c, in_c_per_group, kH, kW = conv.weight.shape
        groups = conv.groups
        out_per_group = out_c // groups
        in_dim = in_c_per_group * kH * kW

        self.out_c = out_c
        self.in_c_per_group = in_c_per_group
        self.kH = kH
        self.kW = kW
        self.groups = groups
        self.out_per_group = out_per_group
        self.angle_names = list(angle_names)

        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for angle in self.angle_names:
            A = nn.Parameter(torch.empty(groups, rank, in_dim))
            B = nn.Parameter(torch.empty(groups, out_per_group, rank))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            nn.init.zeros_(B)
            self.A[angle] = A
            self.B[angle] = B


        self.active_angle = self.angle_names[0]

    #activates the angle
    def set_active_angle(self, angle_name: str) -> None:
        if angle_name not in self.A:
            raise KeyError(f"Unknown angle adapter: {angle_name}")
        self.active_angle = angle_name

    #it only computes AxB. that product is the correction, the delta
    def delta_weight(self, angle_name: Optional[str] = None) -> torch.Tensor:
        name = self.active_angle if angle_name is None else angle_name
        A = self.A[name]
        B = self.B[name]
        delta = torch.matmul(B, A)
        delta = delta.view(
            self.groups,
            self.out_per_group,
            self.in_c_per_group,
            self.kH,
            self.kW,
        )
        return delta.view(self.out_c, self.in_c_per_group, self.kH, self.kW)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.delta_weight() * self.scale
        w_eff = self.base.weight + delta
        return F.conv2d(
            x,
            w_eff,
            bias=self.base.bias,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
        )

#Walks in all the modules I have choosen and applys the lora to the convolutions
def replace_selected_convs_with_multiangle_lora(
    module: nn.Module,
    target_names: Tuple[str, ...],
    angle_names: List[str],
    rank: int = 4,
    alpha: float = 1.0,
) -> int:
    """
    Walk module tree and replace matching nn.Conv2d with MultiAngleLoRAConv2d.
    Returns count of replacements made.
    """
    named = dict(module.named_modules())
    count = 0
    for full_name, sub in list(named.items()):
        if full_name.endswith(".base") or ".base." in full_name:
            continue
        if isinstance(sub, nn.Conv2d) and any(t in full_name for t in target_names):
            parts = full_name.split(".")
            parent = module if len(parts) == 1 else named[".".join(parts[:-1])]
            setattr(
                parent,
                parts[-1],
                MultiAngleLoRAConv2d(sub, angle_names=angle_names, rank=rank, alpha=alpha),
            )
            count += 1
    return count

#flips all the lora layers in the model to the same angle at once
def set_active_angle_adapter(module: nn.Module, angle_name: str) -> None:
    for m in module.modules():
        if isinstance(m, MultiAngleLoRAConv2d):
            m.set_active_angle(angle_name)


def count_multiangle_lora_params(module: nn.Module) -> int:
    total = 0
    for m in module.modules():
        if isinstance(m, MultiAngleLoRAConv2d):
            for angle_name in m.angle_names:
                total += m.A[angle_name].numel() + m.B[angle_name].numel()
    return total

# ============================================================
# YOLO26 Wrapper
# ============================================================

class YOLOv26Wrapper(nn.Module):
    """
    Wraps an Ultralytics YOLO model to:

    1. Return intermediate neck features as a named dict.
       Hooks registered on FPN layers (model.save) and last pre-head layer.
       _register_hooks() must be called again after deepcopy AND after any
       LoRA injection — LoRA replaces layer objects, making old hooks orphaned.

    2. Stay in train mode so model(x) returns raw predictions (no NMS).

    3. Compute supervised detection loss via Ultralytics loss API,
       normalizing box coords by image size (not feature map size).
    """

    def __init__(self, checkpoint_path: str):
        super().__init__()
        _yolo = YOLO(checkpoint_path)
        self.inner = _yolo.model        

        # ── Fix missing loss hyperparameter keys ──────────────────────────────
        if isinstance(self.inner.args, dict):
            args = self.inner.args
        else:
            args = vars(self.inner.args)

        args.setdefault("box", 7.5)
        args.setdefault("cls", 0.5)
        args.setdefault("dfl", 1.5)

        self.inner.args = IterableSimpleNamespace(**args)
        self.inner.criterion = None     # force reinitialization with fixed args
        # ─────────────────────────────────────────────────────────────────────

        self._features: Dict[str, torch.Tensor] = {}
        self._hook_handles: List = []
        self._register_hooks()
        self.inner.train()              # train mode → raw predictions

    # ----------------------------------------------------------
    # Hook registration
    # ----------------------------------------------------------

    def _register_hooks(self) -> None:
        """
        Register forward hooks on FPN layers and the last pre-head layer.
        Safe to call multiple times — removes old hooks first.
        """
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        layers = list(self.inner.model)
        

        # Layers cached by Ultralytics for FPN skip connections
        saved = set(getattr(self.inner, "save", []) or [])
        
        # Also hook the last layer before the Detect head
        for i in range(len(layers) - 1, -1, -1):
            if not isinstance(layers[i], DETECT_TYPES):
                saved.add(i)
                break

        for i, layer in enumerate(layers):
            if isinstance(layer, DETECT_TYPES):
                continue
            if i in saved:
                key = f"layer_{i}"
                h = layer.register_forward_hook(self._make_hook(key))
                self._hook_handles.append(h)

    def _make_hook(self, key: str):
        # 'self' is captured at call time of _register_hooks.
        # After deepcopy + _register_hooks(), self is the copy — not original.
        def fn(_, __, output):
            if isinstance(output, torch.Tensor):
                self._features[key] = output
        return fn

    def print_available_features(self, dummy_input: torch.Tensor) -> None:
        """Run a forward pass in eval mode and print all hooked feature shapes."""
        self._features.clear()
        self.inner.eval()
        with torch.no_grad():
            self.inner(dummy_input)
        self.inner.train()
        print("Available feature keys for cfg.feature_key:")
        for k, v in sorted(self._features.items()):
            print(f"  {k}: {tuple(v.shape)}")

    # ----------------------------------------------------------
    # Forward
    # ----------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = True,
    ) -> Tuple[object, Dict[str, torch.Tensor]] | object:
        self._features.clear()
        preds = self.inner(x)
        if return_features:
            return preds, dict(self._features)
        
        return preds

    # ----------------------------------------------------------
    # Detection loss
    # ----------------------------------------------------------

    def compute_loss(
        self,
        preds,
        images: torch.Tensor,
        boxes_list: List[torch.Tensor],
        labels_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Convert targets to Ultralytics format and call model.loss().
        Normalizes by INPUT IMAGE size (H, W), not feature map size.
        """
        H, W = images.shape[-2:]
        device = images.device

        all_bboxes, all_cls, all_batch_idx = [], [], []

        for b_idx, (boxes, labels) in enumerate(zip(boxes_list, labels_list)):
            if boxes.numel() == 0:
                continue
            x1, y1, x2, y2 = boxes.unbind(1)
            xc = (x1 + x2) / 2.0 / W
            yc = (y1 + y2) / 2.0 / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            all_bboxes.append(torch.stack([xc, yc, bw, bh], dim=1))
            all_cls.append(labels.float())
            all_batch_idx.append(
                torch.full((len(labels),), b_idx, device=device, dtype=torch.float32)
            )
        if not all_bboxes:
            return torch.zeros(1, device=device, requires_grad=True)

        batch = {
            "img":       images,
            "cls":       torch.cat(all_cls),
            "bboxes":    torch.cat(all_bboxes),
            "batch_idx": torch.cat(all_batch_idx),
        }
        loss, _ = self.inner.loss(batch, preds)
        return loss.sum()


def build_yolo_student(checkpoint_path: str, cfg: Optional[DistillConfig] = None) -> YOLOv26Wrapper:
    model = YOLOv26Wrapper(checkpoint_path)
    if cfg is not None and cfg.use_lora:
        angle_names = [angle_to_name(a) for a in cfg.angles_deg]
        n_replaced = replace_selected_convs_with_multiangle_lora(
            model.inner,
            target_names=cfg.lora_target_names,
            angle_names=angle_names,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
        )
        model._register_hooks()
        print(f"[MultiAngleLoRA] Replaced {n_replaced} convs in student.")
    return model


# ============================================================
# Teacher
# ============================================================

class AngleTeacher(nn.Module):
    """
    EMA teacher for one rotation angle.

    W_Tk = W_base + U_k * V_k^T

    ALL teacher parameters follow the student via EMA each batch:
      - base conv weights/biases and non-LoRA layers (params + BN buffers)
      - the matching angle's LoRA adapters U_k, V_k only
    NOTE: base/non-LoRA EMA is a no-op as long as train_proj.py freezes
    every student param except .A./.B. — if you ever unfreeze the
    backbone, teachers will start tracking it (each one independently),
    and the CHECK 3 'base weights equal' assumption must be revisited.
    """
    def __init__(self, student_model, angle_deg, cfg):
        super().__init__()
        self.angle_deg  = angle_deg
        self.angle_name = angle_to_name(angle_deg)
        self.cfg        = cfg

        # deepcopy of student at init; afterwards weights change only via update_ema()
        self.model = copy.deepcopy(student_model)
        self.model._register_hooks()
        set_active_angle_adapter(self.model.inner, self.angle_name)
        self.model.inner.eval()

        # requires_grad=False: teachers never receive gradients.
        # Their weights change only through update_ema().
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update_ema(self, student_model, momentum):
        """
        EMA update for all teacher parameters:
        - LoRA layers: W_base + matching angle U_k, V_k updated via EMA
        - Non-LoRA layers: all params and buffers updated via EMA
        """
        student_modules = dict(student_model.inner.named_modules())

        for t_name, t_module in self.model.inner.named_modules():
            if t_name not in student_modules:
                continue
            s_module = student_modules[t_name]
            if isinstance(t_module, MultiAngleLoRAConv2d):
                # EMA on W_base — teacher must follow student backbone
                t_module.base.weight.data.copy_(
                    momentum * t_module.base.weight.data +
                    (1 - momentum) * s_module.base.weight.data
                )
                if t_module.base.bias is not None:
                    t_module.base.bias.data.copy_(
                        momentum * t_module.base.bias.data +
                        (1 - momentum) * s_module.base.bias.data
                    )
                # EMA on matching angle U_k, V_k only
                t_A = t_module.A[self.angle_name]
                s_A = s_module.A[self.angle_name]
                t_A.data.copy_(momentum * t_A.data + (1 - momentum) * s_A.data)

                t_B = t_module.B[self.angle_name]
                s_B = s_module.B[self.angle_name]
                t_B.data.copy_(momentum * t_B.data + (1 - momentum) * s_B.data)

            else:

                 # ADD THESE TWO LINES:
                if isinstance(t_module, nn.ParameterDict):
                    continue
                if t_name.endswith(".base"):
                    continue
                # non-LoRA layers — EMA all parameters
                for t_p, s_p in zip(
                    t_module.parameters(recurse=False),
                    s_module.parameters(recurse=False)
                ):
                    t_p.data.copy_(
                        momentum * t_p.data + (1 - momentum) * s_p.data
                    )
                # EMA all buffers (BatchNorm running mean, variance)
                for t_b, s_b in zip(
                    t_module.buffers(recurse=False),
                    s_module.buffers(recurse=False)
                ):
                    if torch.is_floating_point(t_b):
                        t_b.data.copy_(
                            momentum * t_b.data + (1 - momentum) * s_b.data
                        )
                    else:
                        t_b.data.copy_(s_b.data)

    @torch.no_grad()
    def forward(self, x):
        set_active_angle_adapter(self.model.inner, self.angle_name)
        self.model.inner.train()
        for m in self.model.inner.modules():
            if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                m.eval()
        try:
            result = self.model(x, return_features=True)
        finally:
            self.model.inner.eval()
        return result



def get_ema_momentum(epoch: int, cfg: DistillConfig) -> float:
    """Linearly increases from ema_start to ema_end over training."""
    t = min(max(epoch / max(cfg.total_epochs - 1, 1), 0.0), 1.0)
    return cfg.ema_start + t * (cfg.ema_end - cfg.ema_start)



# ============================================================
# Losses
# ============================================================

def soft_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    KL(student ∥ teacher) with temperature scaling.
    Normalizes by B * H * W for spatial tensors [B, C, H, W].
    reduction='sum' + manual division avoids the batchmean over-scaling bug
    (batchmean divides by B only, over-scaling spatial losses by H*W).
    """
    s = F.log_softmax(student_logits / temperature, dim=1)
    t = F.softmax(teacher_logits / temperature, dim=1)
    B = s.shape[0]
    spatial = s.shape[2] * s.shape[3] if s.dim() == 4 else 1
    return F.kl_div(s, t, reduction="sum") / (B * spatial) * (temperature ** 2)


def _get_device(x):
    """Recursively find the device of the first tensor in any nested structure."""
    if isinstance(x, torch.Tensor):
        return x.device
    if isinstance(x, dict):
        for v in x.values():
            d = _get_device(v)
            if d is not None:
                return d
    if isinstance(x, (list, tuple)):
        for v in x:
            d = _get_device(v)
            if d is not None:
                return d
    return None


def _unpack_preds(preds):
    """Unwrap YOLO output into [box_tensor, cls_tensor]."""

    if isinstance(preds, dict):
        # print('preds: ', preds)
        # Level 1: {"one2many": {...}} or {"one2one": {...}}
        if "boxes" in preds and "scores" in preds:
            # Level 2: this IS the inner dict we want
            return [preds["boxes"], preds["scores"]]
        
        # Still at level 1 — go deeper
        inner = preds.get("one2one", preds.get("one2many", list(preds.values())[0]))
        return _unpack_preds(inner)

    if isinstance(preds, torch.Tensor):
        return [preds]

    if isinstance(preds, (list, tuple)):
        if all(isinstance(p, torch.Tensor) for p in preds):
            return list(preds)
        return _unpack_preds(preds[0])

    return [preds]


def compute_consistency_loss(student_preds, teacher_preds, temperature, detect_head=None):
    sp = _unpack_preds(student_preds)
    tp = _unpack_preds(teacher_preds)
    
    device = _get_device(sp)
    if device is None:
        device = _get_device(student_preds)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loss = torch.zeros(1, device=device)

    if (isinstance(sp, (list, tuple))
        and len(sp) == 2
        and isinstance(sp[0], torch.Tensor)
        and isinstance(sp[1], torch.Tensor)
        and sp[0].shape[1] == 4):

        box_s, cls_s = sp[0], sp[1]

        if not (isinstance(tp, (list, tuple)) and len(tp) >= 2
                and isinstance(tp[0], torch.Tensor)):
            raise RuntimeError(
                f"compute_consistency_loss: unexpected prediction format — "
                f"{len(tp)} elements, shapes {[tuple(p.shape) for p in tp if isinstance(p, torch.Tensor)]}"
            )

        box_t, cls_t = tp[0], tp[1]

        # focus on person class only (channel 0)
        person_s = cls_s[:, 0:1, :]          # [B, 1, 8400]
        person_t = cls_t[:, 0:1, :].detach() # [B, 1, 8400]

        # BCE with temperature — correct for single class
        soft_target = torch.sigmoid(person_t / temperature)
        cls_loss = F.binary_cross_entropy_with_logits(
            person_s / temperature,
            soft_target,
        ) * (temperature ** 2)

        # box consistency
        box_loss = F.mse_loss(box_s, box_t.detach())

        
        loss = loss + box_loss + cls_loss

        return loss

    raise RuntimeError(
        f"compute_consistency_loss: unexpected prediction format — "
        f"{len(sp)} elements, shapes {[tuple(p.shape) for p in sp if isinstance(p, torch.Tensor)]}"
    )


def compute_centroid_loss(student_feats_orig, teacher_feats_rot, feature_keys, eps: float = 1e-6):
    """
    Per-channel centroid alignment across one or more feature levels, with
    per-layer normalization so that high-magnitude layers (e.g. P5/layer_22)
    do not dominate the low-magnitude ones (e.g. P3/layer_16).

    PER-IMAGE version:
        s = mean over (H, W) of student (upright / a_0) features   -> [B, C]
        t = mean over (H, W) of teacher (rotated / a_k) features   -> [B, C]
        per-image loss = mean_c((s - t)^2) / (mean_c(t^2) + eps)   -> [B], then averaged
    Each image's upright summary is matched to its OWN rotated summary (not the
    batch average). Total = average of loss_k over the requested layers.

    feature_keys : a single key string, or a tuple/list of keys
                   (e.g. ("layer_16", "layer_19", "layer_22")).
    """
    if isinstance(feature_keys, str):
        feature_keys = [feature_keys]

    losses = []
    for key in feature_keys:
        if key not in student_feats_orig:
            raise KeyError(
                f"feature_key '{key}' not found in student features.\n"
                f"Available: {sorted(student_feats_orig.keys())}"
            )
        if key not in teacher_feats_rot:
            raise KeyError(
                f"feature_key '{key}' not found in teacher features."
            )

        # PER-IMAGE: average over spatial only, keep the batch dim -> [B, C].
        # student_feats_orig and teacher_feats_rot share the same batch order,
        # so row i on each side is the SAME image (upright a_0  vs  rotated a_k).
        s = student_feats_orig[key].mean(dim=(2, 3))              # [B, C]
        t = teacher_feats_rot[key].detach().mean(dim=(2, 3))      # [B, C]

        # per-image relative error (normalized by each image's own teacher scale),
        # then averaged over the batch.
        denom = (t * t).mean(dim=1) + eps                         # [B]
        per_img = ((s - t) ** 2).mean(dim=1) / denom             # [B]
        losses.append(per_img.mean())

    return torch.stack(losses).mean()

# ============================================================
# Multi-teacher distillation trainer
# ============================================================

class MultiAngleDistillYOLO(nn.Module):
    """
    Rotation-consistency distillation (Sec. 4 of the paper):

    original view, adapter a0                 -> supervised detection loss
    view rotated by (theta_k - c), adapter k  -> supervised loss (weight 0.1) and
                                                 KL consistency vs teacher k
                                                 (weight lambda_cons, 0 for detection)
    centroid loss: student descriptors on the original view vs EMA teacher k
    on the rotated view (weight lambda_centroid)

    Student: frozen detector; only the per-angle LoRA adapters are trained.
    Teachers: EMA copies of the student; teacher k updates only adapter k.
    """

    def __init__(self, student: YOLOv26Wrapper, cfg: DistillConfig):
        super().__init__()
        self.student = student
         

        self.cfg = cfg

        self.angles = list(cfg.angles_deg)
        self.angle_names = [angle_to_name(a) for a in self.angles]

        # One EMA teacher per ROTATED angle (θ=0 needs no teacher —
        # it is the supervised branch). teachers[i] ↔ angle_names[i+1].
        self.teachers = nn.ModuleList([
            AngleTeacher(student, angle, cfg) for angle in self.angles[1:]
        ])

        # Cache Detect head for correct cls/box channel splitting
        self._detect_head: Optional[Detect] = None
        for m in reversed(list(student.inner.model)):
            if isinstance(m, DETECT_TYPES):
                self._detect_head = m
                break

    def forward_train(
        self,
        images: torch.Tensor,
        targets: Dict,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        images  : [B, C, H, W]
        targets : {
            'boxes':  List[Tensor[re, 4]]  xyxy pixel coords, one per image
            'labels': List[Tensor[N]]     class indices (int64), one per image
        }
        """
        device = images.device
        total_sup  = torch.zeros(1, device=device)
        total_cons = torch.zeros(1, device=device)
        total_cent = torch.zeros(1, device=device)


        for m in self.student.inner.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()

        set_active_angle_adapter(self.student.inner, self.angle_names[0])
        preds0, student_feats_orig = self.student(images, return_features=True)
        total_sup = self.student.compute_loss(
            preds0, images, targets["boxes"], targets["labels"]
        )

        
        warmup_epochs = 0
        orient = targets.get("orient", None)     # [B] each tile's current person orientation (deg)
        B = images.shape[0]
        Himg, Wimg = images.shape[2], images.shape[3]
        if epoch >= warmup_epochs:
            # 2) Rotated views — teachers list contains only rotated angles (a20, a40, ...)
            for teacher, angle, angle_name in zip(self.teachers, self.angles[1:], self.angle_names[1:]):
                # Per-image rotation: rotate each tile by (target - c) so the person
                # lands on THIS teacher's angle. c = 0 (upright/unknown) -> full target.
                if self.cfg.use_orient_targets and orient is not None:
                    applied = [self.cfg.rot_sign * (angle - float(orient[i])) for i in range(B)]
                else:
                    applied = [angle] * B                    # fixed-angle fallback (old behaviour)
                x_rot = rotate_batch_per_image(images, applied)

                # for name, p in self.student.inner.named_parameters():
                #     if ".base." in name:
                #         p.requires_grad = False

                # Student forward — gradients flow through the angle-specific adapter
                set_active_angle_adapter(self.student.inner, angle_name)
                student_preds, student_feats = self.student(x_rot, return_features=True)
                

                # restore W_base for next pass
                # for name, p in self.student.inner.named_parameters():
                #     if ".base." in name:
                #         p.requires_grad = True


                # Teacher forward — no gradients, stable EMA target
                with torch.no_grad():
                    teacher_preds, teacher_feats = teacher(x_rot)

                total_cons = total_cons + compute_consistency_loss(
                    student_preds, teacher_preds,
                    self.cfg.temperature,
                    detect_head=self._detect_head,
                )
                #third change
                # total_cent = total_cent + compute_centroid_loss(
                #     student_feats, teacher_feats, self.cfg.feature_key
                # )
                
                total_cent = total_cent + compute_centroid_loss(
                student_feats_orig, teacher_feats, self.cfg.feature_keys
                        )

                # supervised loss on rotated views — boxes rotated by the SAME per-image angle
                rot_boxes = [rotate_boxes_xyxy(b, applied[i], (Himg, Wimg))
                             for i, b in enumerate(targets["boxes"])]
                total_sup = total_sup + 0.1 * self.student.compute_loss(
                    student_preds, x_rot, rot_boxes, targets["labels"]
                )
        # After the rotated loop, restore for next epoch:
        # for m in self.student.inner.modules():
        #     if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):    <-commented this BN problem
        #         m.train()
        lora_reg = torch.zeros(1, device=device)
        for m in self.student.inner.modules():
            if isinstance(m, MultiAngleLoRAConv2d):
                for ang in m.angle_names:
                    lora_reg = lora_reg + m.delta_weight(ang).norm()
        
        total_loss = (
            total_sup
            + self.cfg.lambda_cons     * total_cons
            + self.cfg.lambda_centroid * total_cent 
            + 0.001 * lora_reg
        )

        stats = {
            "loss_total":    float(total_loss.sum().detach().cpu()),
            "loss_sup":      float(total_sup.sum().detach().cpu()),
            "loss_cons":     float(total_cons.sum().detach().cpu()),
            "loss_centroid": float(total_cent.sum().detach().cpu()),
        }
        
        return total_loss, stats

    @torch.no_grad()
    def update_teachers(self, epoch):
        """
        EMA update for all teachers.
        LoRA layers: W_base updated via EMA + matching angle U_k, V_k updated via EMA
        Non-LoRA layers: all params and buffers updated via EMA
        """
        m = get_ema_momentum(epoch, self.cfg)
        for teacher in self.teachers:
            teacher.update_ema(self.student, momentum=m)

