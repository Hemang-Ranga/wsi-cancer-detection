"""ResNet-50 (timm, ImageNet-pretrained) with a single-logit binary head, TTA and checkpoint I/O.

The model outputs one logit; sigmoid(logit) is the estimated probability that the central 32x32
region of the input patch contains tumour (Kaggle label semantics, see data.py).
"""
from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

from utils import to_builtin

TTA_MODES = ("none", "flips", "d4")


def build_model(name: str = "resnet50.a1_in1k", pretrained: bool = True, drop_rate: float = 0.0) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=1, drop_rate=drop_rate)


def normalization_stats(model: nn.Module) -> tuple[tuple, tuple]:
    cfg = model.pretrained_cfg
    return tuple(cfg["mean"]), tuple(cfg["std"])


# ---------------------------------------------------------------------- test-time augmentation
def dihedral_views(x: torch.Tensor, mode: str = "none"):
    """Yield TTA views of an NCHW batch. All views are D4 transforms, which keep the central
    32x32 label region in place, so averaging their predictions is label-consistent."""
    if mode == "none":
        yield x
    elif mode == "flips":
        yield from (x, x.flip(-1), x.flip(-2), x.flip(-2, -1))
    elif mode == "d4":
        for k in range(4):
            r = torch.rot90(x, k, dims=(-2, -1))
            yield r
            yield r.flip(-1)
    else:
        raise ValueError(f"Unknown TTA mode {mode!r}; choose from {TTA_MODES}")


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, tta: str = "none", amp: bool = True) -> torch.Tensor:
    """Tumour probabilities (N,) for a normalised NCHW batch, averaged over the TTA views."""
    use_amp = amp and x.device.type == "cuda"
    total, n_views = None, 0
    for view in dihedral_views(x, tta):
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(view)
        p = torch.sigmoid(logits.float().squeeze(1))
        total = p if total is None else total + p
        n_views += 1
    return total / n_views


# ---------------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict, epoch: int, metrics: dict, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "model_name": cfg["model"]["name"],
        "config": to_builtin(cfg),
        "epoch": epoch,
        "metrics": to_builtin(metrics),
    }
    # optimizer/scheduler/scaler state dicts hold tensors; everything else is made JSON-like so the
    # checkpoint loads with torch.load(weights_only=True).
    state.update({k: v if k in ("optimizer", "scheduler", "scaler") else to_builtin(v) for k, v in extra.items()})
    torch.save(state, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint. The returned dict contains the training config, so
    inference can reproduce the exact preprocessing (e.g. whether stain normalisation was used)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    if ckpt["config"]["train"].get("channels_last", False):
        model.to(memory_format=torch.channels_last)
    return model, ckpt
