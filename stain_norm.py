"""Macenko stain normalisation (Macenko et al., ISBI 2009) - optional preprocessing component.

The normaliser is fitted once on a reference image (``assets/macenko_reference.png``). For an input it
estimates the haematoxylin/eosin (H&E) stain vectors and stain concentrations, rescales the concentrations
to the reference's 99th percentiles and re-composes the image with the reference stain vectors.

Where the source stain vectors come from:
  * training patches (Kaggle): estimated per 96x96 patch - the dataset has no slide ids;
  * whole-slide inference: estimated once per slide from a mosaic of that slide's tissue patches
    (``with_source``), which is far more stable than per-patch estimation.
Per-patch estimation is unreliable when a patch contains essentially one stain (e.g. pure stroma or a
dense lymphocyte cluster); when estimation fails, ``__call__`` returns the input unchanged.

The shipped reference is a 768x768 mosaic of 64 sharp, tissue-rich 96x96 patches so that its stain
vectors are estimated over nuclei, stroma and vessels together.

CLI:
    python stain_norm.py make-reference                         # mosaic of Kaggle training patches
    python stain_norm.py make-reference --slide data/wsi/x.tif  # ... or of tissue patches of a WSI
    python stain_norm.py demo [--slide a.svs b.tif]             # -> results/stain_normalization_examples.png
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

# Ruifrok & Johnston (2001) optical-density vectors (used for reporting / tests only).
RUIFROK_H = np.array([0.65, 0.70, 0.29]) / np.linalg.norm([0.65, 0.70, 0.29])
RUIFROK_E = np.array([0.07, 0.99, 0.11]) / np.linalg.norm([0.07, 0.99, 0.11])


class StainEstimationError(RuntimeError):
    pass


class MacenkoNormalizer:
    def __init__(self, Io: float = 240, alpha: float = 1.0, beta: float = 0.15, min_tissue_pixels: int = 500):
        self.Io, self.alpha, self.beta = float(Io), float(alpha), float(beta)
        self.min_tissue_pixels = min_tissue_pixels
        self.stain_matrix_ref: np.ndarray | None = None  # (3, 2): columns = H, E optical-density vectors
        self.max_conc_ref: np.ndarray | None = None  # (2,)
        self.source: tuple[np.ndarray, np.ndarray] | None = None  # fixed source estimate (slide level)

    # ------------------------------------------------------------------ core algorithm
    def _optical_density(self, rgb: np.ndarray) -> np.ndarray:
        return -np.log((rgb.reshape(-1, 3).astype(np.float32) + 1.0) / self.Io)

    def estimate(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (stain_matrix (3, 2) with columns [H, E], 99th-percentile concentrations (2,))."""
        od = self._optical_density(rgb)
        tissue = od[np.all(od > self.beta, axis=1)]  # drop transparent / background pixels
        if len(tissue) < self.min_tissue_pixels:
            raise StainEstimationError(f"only {len(tissue)} stained pixels")
        _, eigvecs = np.linalg.eigh(np.cov(tissue, rowvar=False))
        plane = eigvecs[:, 1:3].copy()  # [2nd largest, largest] eigenvectors
        if plane[:, 1].sum() < 0:  # orient the principal axis into the positive OD octant
            plane[:, 1] *= -1
        proj = tissue @ plane
        phi = np.arctan2(proj[:, 1], proj[:, 0])  # in (0, pi) after orientation -> no wrap-around
        min_phi, max_phi = np.percentile(phi, [self.alpha, 100 - self.alpha])
        v1 = plane @ np.array([np.cos(min_phi), np.sin(min_phi)])
        v2 = plane @ np.array([np.cos(max_phi), np.sin(max_phi)])
        # Haematoxylin absorbs more red light than eosin -> larger red-channel OD.
        stain_matrix = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
        conc = np.linalg.pinv(stain_matrix) @ od.T  # (2, N) least-squares concentrations
        max_conc = np.percentile(conc, 99, axis=1)
        if not (np.all(np.isfinite(stain_matrix)) and np.all(np.isfinite(max_conc))) or np.any(max_conc <= 1e-3):
            raise StainEstimationError("degenerate stain estimate")
        if abs(float(stain_matrix[:, 0] @ stain_matrix[:, 1])) > 0.99:  # H and E vectors (almost) collinear
            raise StainEstimationError("stain vectors not separable")
        return stain_matrix.astype(np.float32), max_conc.astype(np.float32)

    def fit(self, reference_rgb: np.ndarray) -> "MacenkoNormalizer":
        self.stain_matrix_ref, self.max_conc_ref = self.estimate(reference_rgb)
        return self

    def with_source(self, source_rgb: np.ndarray) -> "MacenkoNormalizer":
        """Copy of this normaliser that uses one fixed source estimate (e.g. a mosaic of a slide's
        tissue patches) for every image instead of estimating the stains per image."""
        other = copy.copy(self)
        other.source = self.estimate(source_rgb)
        return other

    def transform(self, rgb: np.ndarray) -> np.ndarray:
        if self.stain_matrix_ref is None:
            raise RuntimeError("call fit() with a reference image first")
        h, w, _ = rgb.shape
        stain_matrix, max_conc = self.source if self.source is not None else self.estimate(rgb)
        conc = np.linalg.pinv(stain_matrix) @ self._optical_density(rgb).T
        conc *= (self.max_conc_ref / max_conc)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            out = self.Io * np.exp(-self.stain_matrix_ref @ conc)
        if not np.all(np.isfinite(out)):
            raise StainEstimationError("non-finite normalised values")
        return np.clip(out.T, 0, 255).reshape(h, w, 3).astype(np.uint8)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Normalise; return the input unchanged when it is not an HxWx3 uint8 image or when stain
        estimation is not possible (blank / low-tissue / single-stain / degenerate patches)."""
        if not (isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8):
            return rgb
        try:
            return self.transform(rgb)
        except (StainEstimationError, np.linalg.LinAlgError, ValueError, FloatingPointError):
            return rgb

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_reference(cls, path: str | Path, Io=240, alpha=1.0, beta=0.15) -> "MacenkoNormalizer":
        """Fit on a reference image, or load the parameters fitted on it from the JSON written by
        ``make-reference`` (identical result; lets the Kaggle notebook ship a few numbers, not an image)."""
        norm = cls(Io=Io, alpha=alpha, beta=beta)
        if Path(path).suffix.lower() == ".json":
            meta = json.loads(Path(path).read_text())
            norm.stain_matrix_ref = np.asarray(meta["stain_matrix_HE"], dtype=np.float32)
            norm.max_conc_ref = np.asarray(meta["max_concentration_99pct"], dtype=np.float32)
            return norm
        return norm.fit(np.asarray(Image.open(path).convert("RGB")))

    @classmethod
    def from_config(cls, stain_cfg: dict, root: Path | None = None) -> "MacenkoNormalizer | None":
        """Build from the ``stain_norm`` config section; returns None if disabled."""
        if not stain_cfg.get("enabled", False):
            return None
        ref = Path(stain_cfg["reference"])
        if root is not None and not ref.is_absolute():
            ref = root / ref
        return cls.from_reference(ref, stain_cfg["Io"], stain_cfg["alpha"], stain_cfg["beta"])


def mosaic(patches: list[np.ndarray], cols: int = 8) -> np.ndarray:
    """Tile equally sized patches into one image (row-major); empty slots stay white."""
    h, w, _ = patches[0].shape
    rows = -(-len(patches) // cols)
    out = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for k, p in enumerate(patches):
        out[(k // cols) * h:(k // cols + 1) * h, (k % cols) * w:(k % cols + 1) * w] = p
    return out


# ---------------------------------------------------------------------- CLI
def kaggle_patches(cfg: dict, n: int, seed: int):
    """Yield (name, rgb) for a seeded random sample of Kaggle training patches."""
    import pandas as pd

    root = Path(cfg["data"]["root"])
    df = pd.read_csv(root / cfg["data"]["labels_csv"]).sample(n=n, random_state=seed)
    for pid in df["id"]:
        yield f"kaggle:{pid}", np.asarray(Image.open(root / cfg["data"]["image_dir"] / f"{pid}.tif").convert("RGB"))


def slide_patches(slide_path: str, cfg: dict, n: int, seed: int):
    """Yield (name, rgb) for a seeded random sample of 96x96 tissue patches from a WSI, extracted at the
    training resolution by the same code path as wsi_infer.py."""
    import openslide

    from wsi_infer import analyse_slide, read_at_patch_resolution

    ctx = analyse_slide(slide_path, cfg["wsi"])
    rows, cols, stride = ctx["rows"], ctx["cols"], ctx["stride"]
    pick = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    with openslide.OpenSlide(str(slide_path)) as slide:
        for i in pick:
            r, c = int(rows[i]), int(cols[i])
            yield (f"{Path(slide_path).name}:row{r}_col{c}",
                   read_at_patch_resolution(slide, ctx["plan"], c * stride, r * stride, 96, 96))


def make_reference(candidates, cfg: dict, out_path: Path, grid: int = 8) -> None:
    """Build the reference as a grid x grid mosaic of sharp, tissue-rich patches: candidates (in their
    seeded random order) with >= 70 % tissue pixels (mean OD > beta) and above-median sharpness (variance of the
    Laplacian) are tiled until the mosaic is full."""
    import cv2

    norm = MacenkoNormalizer(cfg["stain_norm"]["Io"], cfg["stain_norm"]["alpha"], cfg["stain_norm"]["beta"])
    cands = []
    for name, rgb in candidates:
        tissue = float((norm._optical_density(rgb).mean(axis=1) > norm.beta).mean())  # incl. pale eosin
        sharp = float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        cands.append((name, rgb, tissue, sharp))
    median_sharp = np.median([c[3] for c in cands])
    chosen = [c for c in cands if c[2] >= 0.7 and c[3] >= median_sharp][: grid * grid]
    if len(chosen) < grid * grid:
        raise RuntimeError(f"only {len(chosen)} suitable patches among {len(cands)} candidates")
    ref = mosaic([c[1] for c in chosen], grid)
    stains, max_conc = norm.estimate(ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ref).save(out_path)
    meta = {"patches": [c[0] for c in chosen], "n_candidates": len(cands), "seed": cfg["seed"],
            "selection": f"first {grid * grid} candidates (seeded order) with >= 70% tissue pixels (mean OD > beta) and "
                         "above-median Laplacian variance",
            "stain_matrix_HE": stains.tolist(), "max_concentration_99pct": max_conc.tolist(),  # full precision
            "cos_to_ruifrok": {"H": round(float(stains[:, 0] @ RUIFROK_H), 4),
                               "E": round(float(stains[:, 1] @ RUIFROK_E), 4)}}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"Reference mosaic saved to {out_path} ({len(chosen)} patches from {len(cands)} candidates; "
          f"cos to Ruifrok H/E = {meta['cos_to_ruifrok']['H']}/{meta['cos_to_ruifrok']['E']})")


def demo(cfg: dict, out_path: Path, slides: list[str] | None, n: int) -> None:
    """Before/after figure. Kaggle patches are normalised per patch (as in training); slide patches with
    a slide-level source estimate from a 64-patch mosaic of the same slide (as in wsi_infer.py)."""
    import viz

    s = cfg["stain_norm"]
    norm = MacenkoNormalizer.from_reference(s["reference"], s["Io"], s["alpha"], s["beta"])
    ref_png = Path(s["reference"]).with_suffix(".png")  # reference picture, if available (not shipped to Kaggle)
    ref = np.asarray(Image.open(ref_png).convert("RGB")) if ref_png.exists() else None
    originals, normalised = [], []
    if slides:
        for slide in slides:
            patches = [rgb for _, rgb in slide_patches(slide, cfg, 64 + n, cfg["seed"] + 1)]
            slide_norm = norm.with_source(mosaic(patches[n:]))
            originals += patches[:n]
            normalised += [slide_norm(p) for p in patches[:n]]
        caption = "slide-level source estimate"
    else:
        originals = [rgb for _, rgb in kaggle_patches(cfg, n, cfg["seed"] + 1)]
        normalised = [norm(p) for p in originals]
        caption = "per-patch source estimate"
    viz.plot_stain_normalization(ref, originals, normalised, out_path, caption)
    print(f"Saved {out_path}")


def main() -> None:
    from utils import load_config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["make-reference", "demo"])
    parser.add_argument("--slide", nargs="*", default=None,
                        help="sample patches from these WSIs instead of the Kaggle training data")
    parser.add_argument("--n", type=int, default=None, help="candidates (make-reference) / examples per source (demo)")
    parser.add_argument("--out", default=None, help="output path")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.command == "make-reference":
        n = args.n or 1000
        if args.slide:
            candidates = (item for s in args.slide for item in slide_patches(s, cfg, n, cfg["seed"]))
        else:
            candidates = kaggle_patches(cfg, n, cfg["seed"])
        make_reference(candidates, cfg, Path(args.out or cfg["stain_norm"]["reference"]))
    else:
        out = Path(args.out or Path(cfg["train"]["results_dir"]) / "stain_normalization_examples.png")
        demo(cfg, out, args.slide, args.n or (4 if args.slide else 8))


if __name__ == "__main__":
    main()
