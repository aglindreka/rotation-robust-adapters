"""e2cnn (steerable, rotation-equivariant) backbone blocks for Ultralytics YOLO"""

from __future__ import annotations

import inspect
import re
import textwrap

import torch
import torch.nn as nn

from e2cnn import gspaces
from e2cnn import nn as enn

GROUP_ORDER = 8
KERNEL = 3
FREQ_CUTOFF = GROUP_ORDER / 2.0
AUTO_RESUME = True
QUIET_PROGRESS = True

_GSPACE = None


def gspace():
    global _GSPACE
    if _GSPACE is None or _GSPACE.fibergroup.order() != GROUP_ORDER:
        _GSPACE = gspaces.Rot2dOnR2(N=GROUP_ORDER)
    return _GSPACE


def regular_type(channels: int) -> enn.FieldType:
    """FieldType holding `channels // GROUP_ORDER` regular fields."""
    gs = gspace()
    fields = max(1, int(channels) // GROUP_ORDER)
    return enn.FieldType(gs, fields * [gs.regular_repr])


def trivial_type(channels: int) -> enn.FieldType:
    gs = gspace()
    return enn.FieldType(gs, int(channels) * [gs.trivial_repr])


def _r2conv(in_type, out_type, k=None, s: int = 1):
    k = KERNEL if k is None else int(k)
    if k % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {k} -- check the YAML "
                         f"args and that register() patched parse_model.")
    return enn.R2Conv(in_type, out_type, kernel_size=k, stride=int(s), padding=k // 2,
                      bias=False, frequencies_cutoff=FREQ_CUTOFF)



class E2Stem(nn.Module):

    def __init__(self, c1, c2, k=None, s=2):
        super().__init__()
        self.in_type = trivial_type(c1)
        self.out_type = regular_type(c2)
        self.block = enn.SequentialModule(_r2conv(self.in_type, self.out_type, k, s),
                                          enn.InnerBatchNorm(self.out_type),
                                          enn.ReLU(self.out_type, inplace=True))

    def forward(self, x):
        return self.block(enn.GeometricTensor(x, self.in_type)).tensor


class E2Conv(nn.Module):
    """Equivariant conv + norm + act. Regular fields in and out."""

    def __init__(self, c1, c2, k=None, s=1):
        super().__init__()
        self.in_type = regular_type(c1)
        self.out_type = regular_type(c2)
        self.block = enn.SequentialModule(_r2conv(self.in_type, self.out_type, k, s),
                                          enn.InnerBatchNorm(self.out_type),
                                          enn.ReLU(self.out_type, inplace=True))

    def forward(self, x):
        return self.block(enn.GeometricTensor(x, self.in_type)).tensor


class E2Block(nn.Module):
    """Residual equivariant block, constant width."""

    def __init__(self, c1, c2, n: int = 1):
        super().__init__()
        assert int(c1) == int(c2), \
            f"E2Block needs c1 == c2, got {c1} vs {c2}."
        self.in_type = regular_type(c1)
        layers = []
        for _ in range(int(n)):
            layers += [_r2conv(self.in_type, self.in_type), enn.InnerBatchNorm(self.in_type),
                       enn.ReLU(self.in_type, inplace=True)]
        self.block = enn.SequentialModule(*layers)

    def forward(self, x):
        gt = enn.GeometricTensor(x, self.in_type)
        return (self.block(gt) + gt).tensor


class E2Pool(nn.Module):

    def __init__(self, c1, c2=None):
        super().__init__()
        self.in_type = regular_type(c1)
        self.pool = enn.PointwiseAvgPoolAntialiased(self.in_type, sigma=0.66, stride=2)

    def forward(self, x):
        return self.pool(enn.GeometricTensor(x, self.in_type)).tensor


class E2GroupPool(nn.Module):

    def __init__(self, c1, c2=None):
        super().__init__()
        self.in_type = regular_type(c1)
        self.pool = enn.GroupPooling(self.in_type)
        self.out_channels = self.pool.out_type.size

    def forward(self, x):
        return self.pool(enn.GeometricTensor(x, self.in_type)).tensor


_E2_MODULES = (E2Stem, E2Conv, E2Block, E2Pool, E2GroupPool)


# Ultralytics integration
def register():
    """Making parse_model treat the E2* modules like standard Conv modules."""
    from ultralytics.nn import tasks
    for mod in _E2_MODULES:
        setattr(tasks, mod.__name__, mod)

    if getattr(tasks, "_e2_patched", False):
        return

    src = textwrap.dedent(inspect.getsource(tasks.parse_model))
    names = ", ".join(m.__name__ for m in _E2_MODULES)
    patched, n = re.subn(r"(base_modules\s*=\s*frozenset\(\s*\{)",
                         r"\1\n            " + names + ",", src, count=1)
    if n != 1:
        raise RuntimeError("Could not patch parse_model: 'base_modules = frozenset({' not "
                           "found. Ultralytics has changed; register() needs updating.")

    patched, n2 = re.subn(r"(\n( +)m_ = torch\.nn\.Sequential\(.*\n)",
                          r"\1\2if m is E2GroupPool:\n\2    c2 = m_.out_channels\n",
                          patched, count=1)
    if n2 != 1:
        raise RuntimeError("Could not patch parse_model: the 'm_ = torch.nn.Sequential(...)' "
                           "line was not found. Ultralytics has changed.")

    exec(compile(patched, "<e2_parse_model_patch>", "exec"), tasks.__dict__)
    tasks._e2_patched = True
    patch_ema()
    patch_save()
    patch_resume()
    patch_final_eval()
    if QUIET_PROGRESS:
        quiet_progress()


def patch_ema():
    from ultralytics.utils import torch_utils
    if getattr(torch_utils, "_e2_ema_patched", False):
        return

    def update(self, model):
        if not getattr(self, "enabled", True):
            return
        self.updates += 1
        d = self.decay(self.updates)
        m = model.module if hasattr(model, "module") else model
        msd = m.state_dict()
        skipped = 0
        for k, v in self.ema.state_dict().items():
            if not v.dtype.is_floating_point:
                continue
            src = msd.get(k)
            if src is None:
                skipped += 1
                continue
            v *= d
            v += (1.0 - d) * src.detach()
        self._e2_skipped = skipped
        with torch.no_grad():
            for mod in self.ema.modules():
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None and buf.grad_fn is not None:
                        mod._buffers[bname] = buf.detach()
        self.ema.train()             # drop the stale filters

    torch_utils.ModelEMA.update = update
    torch_utils._e2_ema_patched = True


def patch_save():
    import pathlib
    from ultralytics.engine.trainer import BaseTrainer
    if getattr(BaseTrainer, "_e2_save_patched", False):
        return

    def save_model(self):
        d = pathlib.Path(self.save_dir) / "weights"
        d.mkdir(parents=True, exist_ok=True)

        def cpu_sd(m):
            return {k: v.detach().cpu() for k, v in m.state_dict().items()}

        ckpt = {"epoch": self.epoch, "best_fitness": self.best_fitness,
                "model_sd": cpu_sd(self.model),
                "ema_sd": cpu_sd(self.ema.ema) if getattr(self, "ema", None) else None,
                "updates": getattr(self.ema, "updates", 0) if getattr(self, "ema", None) else 0,
                "optimizer": self.optimizer.state_dict(), "train_args": vars(self.args)}
        torch.save(ckpt, d / "last.pt")
        if self.best_fitness is not None and self.best_fitness == self.fitness:
            torch.save(ckpt, d / "best.pt")

    BaseTrainer.save_model = save_model
    BaseTrainer._e2_save_patched = True


def patch_resume():
    """Resume from the state-dict checkpoints of patch_save."""
    import pathlib
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils import LOGGER
    if getattr(BaseTrainer, "_e2_resume_patched", False):
        return

    original = BaseTrainer.resume_training

    def resume_training(self, ckpt):
        last = pathlib.Path(self.save_dir) / "weights" / "last.pt"
        if ckpt is None and AUTO_RESUME and last.exists():
            c = torch.load(last, map_location="cpu", weights_only=False)
            if "model_sd" in c:                      # our format
                self.model.load_state_dict(c["model_sd"])
                if self.ema is not None and c.get("ema_sd") is not None:
                    self.ema.ema.train()             # saved in train mode (see patch_ema)
                    self.ema.ema.load_state_dict(c["ema_sd"])
                    self.ema.updates = c.get("updates", 0)
                if c.get("optimizer") is not None:
                    self.optimizer.load_state_dict(c["optimizer"])
                self.best_fitness = c.get("best_fitness", 0.0)
                self.start_epoch = int(c["epoch"]) + 1
                LOGGER.info(f"e2cnn resume: {last} -> starting at epoch "
                            f"{self.start_epoch + 1}/{self.epochs}")
                del c
                return
        return original(self, ckpt)

    BaseTrainer.resume_training = resume_training
    BaseTrainer._e2_resume_patched = True


def quiet_progress():
    """Disable Ultralytics' per-iteration progress bars."""
    from ultralytics.utils import tqdm as _tqdm
    if getattr(_tqdm.TQDM, "_e2_quiet", False):
        return

    original_init = _tqdm.TQDM.__init__

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        original_init(self, *args, **kwargs)

    _tqdm.TQDM.__init__ = __init__
    _tqdm.TQDM._e2_quiet = True


def patch_final_eval():
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils import LOGGER
    if getattr(BaseTrainer, "_e2_final_eval_patched", False):
        return

    def final_eval(self):
        LOGGER.info("e2cnn: skipping built-in final_eval (state-dict checkpoints); "
                    "evaluate with e2_yolo.load_e2_model(<best.pt>).")

    BaseTrainer.final_eval = final_eval
    BaseTrainer._e2_final_eval_patched = True


def load_e2_model(ckpt_path, cfg="yolo26m-e2.yaml", use_ema=True):
    """Rebuild the model from the YAML and load a patch_save checkpoint into it."""
    from ultralytics import YOLO
    model = YOLO(cfg)
    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = c.get("ema_sd") if (use_ema and c.get("ema_sd") is not None) else c["model_sd"]
    model.model.train()          # match the mode the state dict was saved in
    model.model.load_state_dict(sd)
    model.model.eval()           # real train->eval transition: R2Conv expands filters
    print(f"loaded {'ema_sd' if sd is c.get('ema_sd') else 'model_sd'} "
          f"from {ckpt_path} (epoch {c.get('epoch')})")
    return model


register()


# Equivariance tests
def _tiny_net():
    c = 8 * GROUP_ORDER
    return nn.Sequential(E2Stem(3, c, k=3, s=1), E2Block(c, c, n=1),
                         E2GroupPool(c, c // GROUP_ORDER)).eval()


def check_equivariance(tol: float = 5e-2, size: int = 64):
    torch.manual_seed(0)
    net, x = _tiny_net(), torch.randn(1, 3, size, size)
    with torch.no_grad():
        y0, y1 = net(x), net(torch.rot90(x, 1, (2, 3)))
    err = (y0 - torch.rot90(y1, -1, (2, 3))).norm() / y0.norm()
    print(f"[ 90 deg, exact       ] C{GROUP_ORDER} rel. error {err:.4f}  "
          f"{'PASS' if err < tol else 'FAIL -- check field types'}")
    return err.item()


def check_equivariance_interpolated(angle: float = 45.0, size: int = 64):
    """Arbitrary angle via grid_sample: nonzero by construction."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    net, x = _tiny_net(), torch.randn(1, 3, size, size)
    th = torch.tensor(angle * torch.pi / 180.0)

    def mat(t):
        return torch.tensor([[[torch.cos(t), -torch.sin(t), 0.0],
                              [torch.sin(t), torch.cos(t), 0.0]]])

    def rot(t, m):
        g = F.affine_grid(m, t.shape, align_corners=False)
        return F.grid_sample(t, g, align_corners=False)

    with torch.no_grad():
        y0, y1 = net(x), net(rot(x, mat(th)))
    err = (y0 - rot(y1, mat(-th))).norm() / y0.norm()
    print(f"[{angle:5.1f} deg, interpolated] C{GROUP_ORDER} rel. error {err:.4f}")
    return err.item()


if __name__ == "__main__":
    check_equivariance()
    for a in (15.0, 30.0, 45.0):
        check_equivariance_interpolated(a)
