"""Grad-CAM (Selvaraju et al., ICCV 2017) for the ResNet-50 patch classifier.

    # Kaggle validation patches (needs the Kaggle data - run inside train_kaggle.ipynb):
    python gradcam.py --checkpoint checkpoints/best.pt --source val
    # Patches from a slide processed by wsi_infer.py (works locally):
    python gradcam.py --checkpoint checkpoints/best.pt --source wsi --slide data/wsi/slide.tif \
        --predictions results/wsi/slide/patch_predictions.csv
    # Arbitrary 96x96 RGB patches:
    python gradcam.py --checkpoint checkpoints/best.pt --source images --images a.png b.tif

By default the map explains the *predicted* class (+logit if P(tumour) >= 0.5, otherwise -logit), so a
negative patch shows the evidence for "no tumour in the centre". Use --target tumour to always explain
the tumour logit.

Resolution caveat: for a 96x96 input, ResNet-50's layer4 output is only 3x3 and layer3 is 6x6. The
upsampled maps show which part of the patch drove the score; they are not tumour outlines.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import viz
from data import PatchTransform, build_datasets
from model import load_checkpoint, normalization_stats, predict_proba
from stain_norm import MacenkoNormalizer
from utils import ROOT, get_device, load_config


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer_names=("layer4", "layer3")):
        self.model = model
        self.layer_names = list(layer_names)
        self.acts, self.grads = {}, {}
        self.handles = [model.get_submodule(n).register_forward_hook(self._hook(n)) for n in self.layer_names]

    def _hook(self, name):
        def fn(module, inputs, output):
            self.acts[name] = output
            output.register_hook(lambda grad: self.grads.__setitem__(name, grad))
        return fn

    def __call__(self, x: torch.Tensor, target: str = "predicted"):
        """x: normalised NCHW batch. Returns (P(tumour) (N,), {layer: maps (N, H, W) in [0, 1]})."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x).squeeze(1).float()  # full precision for stable gradients
            sign = torch.ones_like(logits) if target == "tumour" else torch.where(logits >= 0, 1.0, -1.0)
            (logits * sign).sum().backward()  # samples are independent in eval mode (BatchNorm frozen)
        cams = {}
        for name in self.layer_names:
            a, g = self.acts[name].detach().float(), self.grads[name].detach().float()
            weights = g.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
            cam = F.relu((weights * a).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            cams[name] = (cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)).cpu().numpy()
        return torch.sigmoid(logits.detach()).cpu().numpy(), cams

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def explain(model, images: list[np.ndarray], device, target: str = "predicted", layers=("layer4", "layer3")):
    """Grad-CAM for a list of uint8 96x96x3 patches (already stain-normalised if applicable)."""
    mean, std = normalization_stats(model)
    tf = PatchTransform(False, mean, std)
    x = torch.stack([tf(im) for im in images]).to(device)
    cam = GradCAM(model, layers)
    try:
        probs, maps = cam(x, target)
    finally:
        cam.remove()
    sizes = {k: cam.acts[k].shape[-1] for k in maps}  # spatial size of each layer's feature map
    return probs, {f"{k} ({sizes[k]}x{sizes[k]})": v for k, v in maps.items()}


def _title(label, p) -> str:
    return f"p={p:.2f}" if label is None else f"label {int(label)} | p={p:.2f}"


# ---------------------------------------------------------------------- patch sources
def validation_samples(cfg: dict, model, device, n: int, pool: int = 4000):
    """Random (seeded, not cherry-picked) positive and negative validation patches, plus errors."""
    mean, std = normalization_stats(model)
    normalizer = MacenkoNormalizer.from_config(cfg["stain_norm"], ROOT)
    _, val_ds, _, _ = build_datasets(cfg, mean, std, normalizer)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(val_ds), size=min(pool, len(val_ds)), replace=False)
    probs = []
    for chunk in np.array_split(idx, max(1, len(idx) // 256)):
        x = torch.stack([val_ds[int(i)][0] for i in chunk]).to(device)
        probs.append(predict_proba(model, x, amp=False).cpu().numpy())
    probs, labels = np.concatenate(probs), val_ds.labels[idx]
    pick = lambda m: list(rng.permutation(idx[m])[:n])  # noqa: E731
    groups = {
        "samples": pick(labels == 1) + pick(labels == 0),
        "errors": pick((labels == 1) & (probs < 0.5)) + pick((labels == 0) & (probs >= 0.5)),
    }
    return {k: ([val_ds.load_rgb(int(i)) for i in v], [val_ds.labels[int(i)] for i in v], [str(val_ds.ids[int(i)]) for i in v])
            for k, v in groups.items()}


def wsi_samples(slide_path, predictions_csv, wcfg: dict, n: int, normalizer=None, seed: int = 0):
    """Highest-probability patches and random low-probability patches from a processed slide."""
    import openslide

    from wsi_infer import plan_read, read_at_patch_resolution, slide_mpp

    df = pd.read_csv(predictions_csv)
    stats = json.loads((Path(predictions_csv).parent / "stats.json").read_text())
    stride = stats["patches"]["stride"]
    rng = np.random.default_rng(seed)
    low = df[df["prob"] < 0.5]
    chosen = pd.concat([df.nlargest(n, "prob"), low.iloc[rng.permutation(len(low))[:n]]])
    images = []
    with openslide.OpenSlide(str(slide_path)) as slide:
        mpp0, _ = slide_mpp(slide, wcfg.get("fallback_mpp"))
        plan = plan_read(slide, mpp0, wcfg["target_mpp"], wcfg["mpp_tolerance"])
        for _, r in chosen.iterrows():
            rgb = read_at_patch_resolution(slide, plan, int(r["col"]) * stride, int(r["row"]) * stride, 96, 96)
            images.append(normalizer(rgb) if normalizer is not None else rgb)
    names = [f"x={r.x_level0}, y={r.y_level0}" for r in chosen.itertuples()]
    return images, [None] * len(images), names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--source", choices=["val", "wsi", "images"], default="val")
    parser.add_argument("--n", type=int, default=4, help="patches per group (positive/negative)")
    parser.add_argument("--target", choices=["predicted", "tumour"], default="predicted")
    parser.add_argument("--slide", help="--source wsi: slide path")
    parser.add_argument("--predictions", help="--source wsi: patch_predictions.csv from wsi_infer.py")
    parser.add_argument("--images", nargs="*", help="--source images: 96x96 RGB patch files")
    parser.add_argument("--config", default="config.yaml", help="config for WSI settings (--source wsi)")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    model.to(memory_format=torch.contiguous_format)
    cfg = ckpt["config"]
    target_txt = "predicted class" if args.target == "predicted" else "tumour logit"

    if args.source == "val":
        out = Path(args.out or cfg["train"]["results_dir"])
        groups = validation_samples(cfg, model, device, args.n)
        captions = {"samples": f"Grad-CAM on random validation patches: {args.n} label-1, {args.n} label-0 "
                               f"(explaining the {target_txt})",
                    "errors": f"Grad-CAM on misclassified validation patches: false negatives, then false positives "
                              f"(explaining the {target_txt})"}
        for name, (images, labels, ids) in groups.items():
            if not images:
                print(f"No {name} to show.")
                continue
            probs, maps = explain(model, images, device, args.target)
            viz.plot_gradcam_grid(images, maps, [_title(y, p) for y, p in zip(labels, probs)],
                                  out / f"gradcam_val_{name}.png", captions[name])
            (out / f"gradcam_val_{name}.json").write_text(json.dumps(
                [{"id": i, "label": int(y), "prob": float(p)} for i, y, p in zip(ids, labels, probs)], indent=2))
            print(f"Saved {out / f'gradcam_val_{name}.png'}")
        return

    normalizer = MacenkoNormalizer.from_config(cfg["stain_norm"], ROOT)
    if args.source == "wsi":
        if not (args.slide and args.predictions):
            parser.error("--source wsi needs --slide and --predictions")
        wcfg = load_config(args.config)["wsi"]
        images, labels, _ = wsi_samples(args.slide, args.predictions, wcfg, args.n, normalizer, cfg["seed"])
        out = Path(args.out or Path(args.predictions).parent)
        path = out / "gradcam_wsi_patches.png"
        caption = (f"Grad-CAM on {Path(args.slide).name}: {args.n} highest-probability patches, then {args.n} random "
                   f"patches with p < 0.5 (no ground truth; explaining the {target_txt})")
    else:
        if not args.images:
            parser.error("--source images needs --images")
        images = [np.asarray(Image.open(p).convert("RGB").resize((96, 96))) for p in args.images]
        images = [normalizer(im) if normalizer is not None else im for im in images]
        labels = [None] * len(images)
        out = Path(args.out or cfg["train"]["results_dir"])
        path = out / "gradcam_images.png"
        caption = f"Grad-CAM (explaining the {target_txt})"
    probs, maps = explain(model, images, device, args.target)
    viz.plot_gradcam_grid(images, maps, [_title(y, p) for y, p in zip(labels, probs)], path, caption)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
