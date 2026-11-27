"""Whole-slide image (WSI) inference with OpenSlide.

    python wsi_infer.py --slide data/wsi/slide.svs --checkpoint checkpoints/best.pt
    python wsi_infer.py --slide data/wsi/patient_099_node_4.tif --annotation data/wsi/patient_099_node_4.xml

Pipeline
  1. Inspect the slide: level-0 size, pyramid levels, downsample factors, MPP metadata.
  2. Pick the read level/resampling so that patches match the training resolution
     (Kaggle/PCam: ~0.972 um/px, i.e. 40x scans downsampled 4x to ~10x).
  3. Thumbnail + Otsu tissue segmentation (HSV saturation channel).
  4. Regular grid of 96x96 patches with a configurable stride; a patch is extracted only if its
     central 32x32 region is mostly tissue. Patches are read tile-by-tile (one OpenSlide call per
     tile of up to 16x16 patches) in DataLoader workers and classified in GPU batches (AMP, optional TTA).
  5. Each probability is written to the heatmap cells covered by the patch's *central 32x32 region*,
     because that is the region the Kaggle label - and therefore the prediction - refers to.
     With the default stride of 32 the centre regions tile the tissue exactly.

Coordinate frames
  level 0    native slide pixels (W0 x H0), mpp0 um/px
  patch grid virtual frame at the patch resolution; 1 grid px = f level-0 px. Patch (r, c) has its
             top-left corner at (c * stride, r * stride) and its label region at +32 px.
  heatmap    cells of `cell` = gcd(stride, 32) grid px, so centre regions align with whole cells.
  thumbnail  display image; sx, sy = level-0 px per thumbnail px.

The reported tumour-positive tissue percentage is a PATCH-LEVEL ESTIMATE (see PATCH_LEVEL_NOTE). It is
not a pixel-accurate tumour segmentation and has not been validated as a clinical measurement.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import viz
from data import CENTER_OFFSET, CENTER_SIZE, PATCH_SIZE
from model import TTA_MODES, load_checkpoint, normalization_stats, predict_proba
from stain_norm import MacenkoNormalizer, StainEstimationError, mosaic
from utils import ROOT, describe_device, get_device, load_config, to_builtin

PATCH_LEVEL_NOTE = (
    "Patch-level estimate: the share of analysed tissue, in units of 32x32-px patch centre regions "
    "(~31 um at 0.97 um/px), whose patch was classified tumour-positive at the given threshold. It is "
    "not a pixel-accurate tumour segmentation and not a validated clinical measurement."
)


# ---------------------------------------------------------------------- slide inspection
def slide_mpp(slide: openslide.OpenSlide, fallback: float | None = None) -> tuple[float, str]:
    """Level-0 microns per pixel and where the value came from."""
    p = slide.properties
    mx, my = p.get(openslide.PROPERTY_NAME_MPP_X), p.get(openslide.PROPERTY_NAME_MPP_Y)
    if mx and my:
        return (float(mx) + float(my)) / 2, "openslide.mpp-x/y metadata"
    unit, xres = p.get("tiff.ResolutionUnit"), p.get("tiff.XResolution")
    if xres and unit in ("centimeter", "inch"):
        return (1e4 if unit == "centimeter" else 25400.0) / float(xres), f"TIFF resolution tag ({unit})"
    if fallback:
        return float(fallback), "user-supplied fallback MPP"
    obj = p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
    if obj:
        return 10.0 / float(obj), f"approximated from objective power {obj}x (10 / power)"
    raise ValueError("Slide has no MPP metadata; pass --mpp or set wsi.fallback_mpp.")


def inspect_slide(slide: openslide.OpenSlide, path, fallback_mpp: float | None = None) -> dict:
    mpp, source = slide_mpp(slide, fallback_mpp)
    w0, h0 = slide.dimensions
    return {
        "file": Path(path).name,
        "vendor": slide.properties.get(openslide.PROPERTY_NAME_VENDOR, "unknown"),
        "level0_dimensions": [w0, h0],
        "level_count": slide.level_count,
        "level_dimensions": [list(d) for d in slide.level_dimensions],
        "level_downsamples": [round(d, 4) for d in slide.level_downsamples],
        "level_mpp": [round(mpp * d, 4) for d in slide.level_downsamples],
        "mpp": round(mpp, 5),
        "mpp_source": source,
        "objective_power": slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER),
        "physical_size_mm": [round(w0 * mpp / 1000, 2), round(h0 * mpp / 1000, 2)],
    }


@dataclass
class ReadPlan:
    level: int  # pyramid level that is read
    level_downsample: float
    f: float  # level-0 pixels per patch-grid pixel
    resample: bool  # True if regions are resized to the patch resolution after reading
    patch_mpp: float  # effective um/px of the extracted patches


def plan_read(slide: openslide.OpenSlide, mpp0: float, target_mpp: float, tol: float = 0.05) -> ReadPlan:
    """Read from the coarsest level that is still at least as fine as the target (so we only ever
    downsample). If that level is within `tol` of the target it is used natively, else regions are
    resized to exactly `target_mpp`."""
    level = 0
    for lvl, ds in enumerate(slide.level_downsamples):  # ordered fine -> coarse
        if mpp0 * ds <= target_mpp * (1 + tol):
            level = lvl
    ds = float(slide.level_downsamples[level])
    if abs(mpp0 * ds / target_mpp - 1) <= tol:
        return ReadPlan(level, ds, ds, False, mpp0 * ds)
    return ReadPlan(level, ds, target_mpp / mpp0, True, target_mpp)


def read_rgb(slide: openslide.OpenSlide, location, level: int, size) -> np.ndarray:
    """read_region returns RGBA; transparent (unscanned) areas are composited onto white."""
    rgba = np.asarray(slide.read_region(location, level, size))
    rgb, alpha = rgba[..., :3], rgba[..., 3:]
    if (alpha < 255).any():
        a = alpha.astype(np.float32) / 255.0
        rgb = (rgb * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return np.ascontiguousarray(rgb)


# ---------------------------------------------------------------------- tissue segmentation
def otsu_tissue_mask(rgb: np.ndarray, min_saturation: int = 15, min_area_px: int = 0) -> tuple[np.ndarray, float]:
    """Tissue = HSV saturation above Otsu's threshold (glass/background is grey-white, i.e. unsaturated).
    Near-black pixels (scanner borders) are excluded; small speckles are removed morphologically."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    thr, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((sat > max(thr, min_saturation)) & (hsv[..., 2] > 30)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(min_area_px, 1)
    return keep[labels], float(thr)


def detect_tissue(slide: openslide.OpenSlide, mpp0: float, wcfg: dict, max_size: int = 8192):
    """Compute the tissue mask on a low-resolution image at ~wcfg['tissue_mpp'] um/px.
    Returns (mask, (sx, sy) level-0 px per mask px, otsu_threshold)."""
    w0, h0 = slide.dimensions
    scale = max(wcfg["tissue_mpp"] / mpp0, 1.0, max(w0, h0) / max_size)
    img = np.asarray(slide.get_thumbnail((max(1, round(w0 / scale)), max(1, round(h0 / scale)))).convert("RGB"))
    sx, sy = w0 / img.shape[1], h0 / img.shape[0]
    min_area_px = int(wcfg["min_component_um2"] / (sx * mpp0 * sy * mpp0))
    mask, thr = otsu_tissue_mask(img, wcfg["min_saturation"], min_area_px)
    return mask, (sx, sy), thr


# ---------------------------------------------------------------------- patch grid and heatmap geometry
def patch_grid_shape(w0: int, h0: int, f: float, stride: int, patch: int = PATCH_SIZE):
    """Number of patch positions (nx, ny) and slide extent (Wp, Hp) in patch-grid pixels."""
    wp, hp = int(w0 / f), int(h0 / f)
    nx = max((wp - patch) // stride + 1, 0)
    ny = max((hp - patch) // stride + 1, 0)
    return nx, ny, wp, hp


def centre_tissue_fraction(mask: np.ndarray, sx: float, sy: float, f: float, nx: int, ny: int, stride: int):
    """Tissue fraction of every patch's central 32x32 region, via an integral image. Returns (ny, nx)."""
    h, w = mask.shape
    integral = cv2.integral(mask.astype(np.uint8)).astype(np.float64)

    def bounds(n: int, s: float, limit: int):
        start = (np.arange(n) * stride + CENTER_OFFSET) * f / s
        end = start + CENTER_SIZE * f / s
        a = np.clip(np.floor(start).astype(int), 0, limit - 1)
        b = np.clip(np.ceil(end).astype(int), a + 1, limit)
        return a, b

    x0, x1 = bounds(nx, sx, w)
    y0, y1 = bounds(ny, sy, h)
    total = integral[y1][:, x1] - integral[y0][:, x1] - integral[y1][:, x0] + integral[y0][:, x0]
    return total / ((y1 - y0)[:, None] * (x1 - x0)[None, :])


def heatmap_cell_size(stride: int) -> int:
    if stride <= 0 or stride % 8:
        raise ValueError("stride must be a positive multiple of 8")
    return math.gcd(stride, CENTER_SIZE)


def accumulate_heatmap(rows, cols, probs, stride: int, shape) -> np.ndarray:
    """Average each patch probability into the heatmap cells covered by its central 32x32 region.
    Cells that no centre region covers stay NaN ("not analysed")."""
    cell = heatmap_cell_size(stride)
    k = CENTER_SIZE // cell
    r0 = (np.asarray(rows) * stride + CENTER_OFFSET) // cell
    c0 = (np.asarray(cols) * stride + CENTER_OFFSET) // cell
    total = np.zeros(shape, np.float64)
    count = np.zeros(shape, np.int32)
    for dy in range(k):
        for dx in range(k):
            np.add.at(total, (r0 + dy, c0 + dx), probs)
            np.add.at(count, (r0 + dy, c0 + dx), 1)
    heat = np.full(shape, np.nan, np.float32)
    covered = count > 0
    heat[covered] = total[covered] / count[covered]
    return heat


def heatmap_to_thumbnail(heat: np.ndarray, thumb_shape, sx: float, sy: float, f: float, cell: int) -> np.ndarray:
    """Nearest-cell lookup for every thumbnail pixel centre (thumbnail px -> level 0 -> grid -> cell)."""
    th, tw = thumb_shape[:2]
    c = np.clip(((np.arange(tw) + 0.5) * sx / f / cell).astype(int), 0, heat.shape[1] - 1)
    r = np.clip(((np.arange(th) + 0.5) * sy / f / cell).astype(int), 0, heat.shape[0] - 1)
    return heat[np.ix_(r, c)]


def make_tiles(rows: np.ndarray, cols: np.ndarray, tile: int):
    """Group kept patch positions into tiles of tile x tile grid positions.
    Returns a list of (row0, col0, n_rows, n_cols, patch_indices)."""
    keys = np.stack([rows // tile, cols // tile], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    tiles = []
    for idx in groups:
        r, c = rows[idx], cols[idx]
        r0, c0 = int(r.min()), int(c.min())
        tiles.append((r0, c0, int(r.max()) - r0 + 1, int(c.max()) - c0 + 1, idx))
    return tiles


def read_at_patch_resolution(slide: openslide.OpenSlide, plan: ReadPlan, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Read the region [x, x+w) x [y, y+h), given in patch-grid pixels, at the patch resolution."""
    loc = (int(round(x * plan.f)), int(round(y * plan.f)))  # level-0 coordinates
    size = (max(1, round(w * plan.f / plan.level_downsample)), max(1, round(h * plan.f / plan.level_downsample)))
    region = read_rgb(slide, loc, plan.level, size)
    if size != (w, h):
        interp = cv2.INTER_AREA if size[0] > w else cv2.INTER_LINEAR
        region = cv2.resize(region, (w, h), interpolation=interp)
    return region


class TileDataset(Dataset):
    """One item = all kept patches of one tile, read with a single OpenSlide call.
    The slide is opened lazily so that each DataLoader worker has its own handle."""

    def __init__(self, slide_path, tiles, rows, cols, plan: ReadPlan, stride: int, normalizer=None):
        self.slide_path, self.tiles, self.rows, self.cols = str(slide_path), tiles, rows, cols
        self.plan, self.stride, self.normalizer = plan, stride, normalizer
        self._slide = None

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int):
        if self._slide is None:
            self._slide = openslide.OpenSlide(self.slide_path)
        r0, c0, nr, nc, idx = self.tiles[i]
        p, s = PATCH_SIZE, self.stride
        region = read_at_patch_resolution(self._slide, self.plan, c0 * s, r0 * s, (nc - 1) * s + p, (nr - 1) * s + p)
        ys, xs = (self.rows[idx] - r0) * s, (self.cols[idx] - c0) * s
        patches = np.stack([region[y:y + p, x:x + p] for y, x in zip(ys, xs)])
        if self.normalizer is not None:
            patches = np.stack([self.normalizer(q) for q in patches])
        return torch.from_numpy(patches), torch.from_numpy(idx)


def iterate_tiles(dataset: TileDataset, num_workers: int = 0, read_threads: int = 0, pin_memory: bool = False):
    """Yield (patches, indices) per tile, reading ahead while the GPU works.

    num_workers > 0: DataLoader worker processes (useful on Linux when reading/resampling is the
    bottleneck). Otherwise `read_threads` background threads prefetch tiles in the same process;
    OpenSlide and OpenCV release the GIL, and no process start-up cost is paid (relevant on Windows)."""
    if num_workers > 0:
        yield from DataLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers,
                              pin_memory=pin_memory)
        return
    if read_threads <= 0:
        for i in range(len(dataset)):
            yield dataset[i]
        return
    dataset[0] if len(dataset) else None  # open the slide handle once before threads share it
    with ThreadPoolExecutor(read_threads) as pool:
        pending, next_i = deque(), 0
        while next_i < len(dataset) and len(pending) < 2 * read_threads:  # bounded prefetch queue
            pending.append(pool.submit(dataset.__getitem__, next_i))
            next_i += 1
        while pending:
            item = pending.popleft().result()
            if next_i < len(dataset):
                pending.append(pool.submit(dataset.__getitem__, next_i))
                next_i += 1
            yield item


# ---------------------------------------------------------------------- pipeline
def analyse_slide(slide_path, wcfg: dict) -> dict:
    """Model-free steps: slide inspection, read plan, thumbnail, tissue mask and patch selection."""
    if int(wcfg["patch_size"]) != PATCH_SIZE:
        raise ValueError("The model was trained on 96x96 patches; wsi.patch_size must be 96.")
    stride = int(wcfg["stride"])
    cell = heatmap_cell_size(stride)
    with openslide.OpenSlide(str(slide_path)) as slide:
        info = inspect_slide(slide, slide_path, wcfg.get("fallback_mpp"))
        mpp0, (w0, h0) = info["mpp"], slide.dimensions
        plan = plan_read(slide, mpp0, wcfg["target_mpp"], wcfg["mpp_tolerance"])
        thumb = np.asarray(slide.get_thumbnail((wcfg["thumbnail_size"], wcfg["thumbnail_size"])).convert("RGB"))
        mask, (msx, msy), otsu_thr = detect_tissue(slide, mpp0, wcfg)
    nx, ny, wp, hp = patch_grid_shape(w0, h0, plan.f, stride)
    frac = centre_tissue_fraction(mask, msx, msy, plan.f, nx, ny, stride) if nx and ny else np.zeros((ny, nx))
    rows, cols = np.nonzero(frac >= wcfg["min_tissue_fraction"])
    return {"slide_path": str(slide_path), "info": info, "plan": plan, "stride": stride, "cell": cell,
            "thumb": thumb, "thumb_scale": (w0 / thumb.shape[1], h0 / thumb.shape[0]),
            "mask": mask, "mask_scale": (msx, msy), "otsu_threshold": otsu_thr, "grid": (nx, ny),
            "rows": rows, "cols": cols, "heat_shape": (math.ceil(hp / cell), math.ceil(wp / cell))}


@torch.no_grad()
def classify_patches(ctx: dict, model, wcfg: dict, device: torch.device, normalizer=None, amp: bool = True,
                     report=None) -> np.ndarray:
    """Read the selected patches tile by tile (DataLoader workers) and classify them in GPU batches."""
    rows, cols = ctx["rows"], ctx["cols"]
    probs = np.full(len(rows), np.nan, np.float32)
    if len(rows) == 0:
        return probs
    report = report or (lambda frac, msg: None)
    mean_cfg, std_cfg = normalization_stats(model)
    mean = torch.tensor(mean_cfg, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_cfg, device=device).view(1, 3, 1, 1)
    tiles = make_tiles(rows, cols, int(wcfg["tile_patches"]))
    dataset = TileDataset(ctx["slide_path"], tiles, rows, cols, ctx["plan"], ctx["stride"], normalizer)
    loader = iterate_tiles(dataset, int(wcfg["num_workers"]), int(wcfg.get("read_threads", 0)),
                           pin_memory=device.type == "cuda")
    bs, tta = int(wcfg["batch_size"]), wcfg["tta"]

    def classify(x_uint8: torch.Tensor, idx: torch.Tensor) -> None:
        x = x_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
        probs[idx.numpy()] = predict_proba(model, x, tta=tta, amp=amp).cpu().numpy()

    buf_x, buf_i, n_buf, done = [], [], 0, 0
    for patches, idx in loader:
        buf_x.append(patches)
        buf_i.append(idx)
        n_buf += len(idx)
        if n_buf >= bs:
            x, i = torch.cat(buf_x), torch.cat(buf_i)
            n_full = (len(i) // bs) * bs
            for s in range(0, n_full, bs):
                classify(x[s:s + bs], i[s:s + bs])
            buf_x, buf_i, n_buf = [x[n_full:]], [i[n_full:]], len(i) - n_full
            done += n_full
            report(0.05 + 0.9 * done / len(rows), f"classified {done:,}/{len(rows):,} patches")
    if n_buf:
        classify(torch.cat(buf_x), torch.cat(buf_i))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return probs


def build_result(ctx: dict, probs, wcfg: dict, inference_s=None, device=None, stain_norm: str = "off") -> dict:
    """Heatmap, display images, per-patch table and statistics (prediction parts only if probs given)."""
    info, plan, stride, cell = ctx["info"], ctx["plan"], ctx["stride"], ctx["cell"]
    rows, cols, thumb = ctx["rows"], ctx["cols"], ctx["thumb"]
    (tsx, tsy), (msx, msy), mpp0 = ctx["thumb_scale"], ctx["mask_scale"], info["mpp"]
    n_grid, n_kept = ctx["grid"][0] * ctx["grid"][1], len(rows)
    mask_thumb = cv2.resize(ctx["mask"].astype(np.uint8), (thumb.shape[1], thumb.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    covered = accumulate_heatmap(rows, cols, np.zeros(n_kept, np.float32), stride, ctx["heat_shape"])
    analysed_thumb = ~np.isnan(heatmap_to_thumbnail(covered, thumb.shape, tsx, tsy, plan.f, cell))
    stats = {
        "slide": info,
        "resolution": {
            "target_mpp": wcfg["target_mpp"], "read_level": plan.level,
            "read_level_downsample": round(plan.level_downsample, 4),
            "read_level_mpp": round(mpp0 * plan.level_downsample, 4),
            "patch_mpp": round(plan.patch_mpp, 4), "resampled_after_read": plan.resample,
            "level0_px_per_patch_px": round(plan.f, 4),
            "patch_field_of_view_um": round(PATCH_SIZE * plan.patch_mpp, 1),
            "label_region_um": round(CENTER_SIZE * plan.patch_mpp, 1),
        },
        "tissue": {
            "method": "Otsu threshold on HSV saturation + morphological clean-up",
            "otsu_threshold": ctx["otsu_threshold"], "mask_mpp": round(msx * mpp0, 2),
            "tissue_area_mm2": round(float(ctx["mask"].sum()) * msx * msy * (mpp0 / 1000) ** 2, 2),
        },
        "patches": {
            "patch_size": PATCH_SIZE, "stride": stride, "min_tissue_fraction": wcfg["min_tissue_fraction"],
            "grid_positions": n_grid, "extracted_tissue_patches": n_kept,
            "skipped_background_patches": n_grid - n_kept,
        },
    }
    patches = pd.DataFrame({
        "row": rows, "col": cols,
        "x_level0": np.round(cols * stride * plan.f).astype(int),  # top-left of the 96x96 patch
        "y_level0": np.round(rows * stride * plan.f).astype(int),
        "centre_x_level0": np.round((cols * stride + CENTER_OFFSET) * plan.f).astype(int),  # top-left of label region
        "centre_y_level0": np.round((rows * stride + CENTER_OFFSET) * plan.f).astype(int),
        "size_level0": round(PATCH_SIZE * plan.f, 2),
    })
    result = {"stats": stats, "thumbnail": thumb, "tissue_mask": mask_thumb, "analysed": analysed_thumb,
              "patches": patches, "plan": asdict(plan), "thumb_scale": (tsx, tsy), "cell": cell}
    if probs is None:
        return result

    threshold = float(wcfg["threshold"])
    heat = accumulate_heatmap(rows, cols, probs, stride, ctx["heat_shape"])
    heat_thumb = heatmap_to_thumbnail(heat, thumb.shape, tsx, tsy, plan.f, cell)
    analysed = ~np.isnan(heat)
    positive = analysed & (np.nan_to_num(heat, nan=0.0) >= threshold)
    cell_mm2 = (cell * plan.patch_mpp / 1000) ** 2
    n_pos = int((probs >= threshold).sum())
    stats["inference"] = {
        "device": describe_device(device), "batch_size": int(wcfg["batch_size"]), "tta": wcfg["tta"],
        "num_workers": int(wcfg["num_workers"]), "stain_normalization": stain_norm,
        "inference_seconds": round(inference_s, 2),
        "patches_per_second": round(n_kept / inference_s, 1) if n_kept and inference_s else None,
    }
    stats["predictions"] = {
        "threshold": threshold,
        "positive_patches": n_pos,
        "positive_patch_percent": round(100 * n_pos / n_kept, 2) if n_kept else None,
        "tumor_positive_tissue_percent": round(100 * positive.sum() / analysed.sum(), 2) if analysed.any() else None,
        "tumor_positive_area_mm2_estimate": round(positive.sum() * cell_mm2, 3),
        "analysed_tissue_area_mm2": round(analysed.sum() * cell_mm2, 2),
        "mean_probability": round(float(np.mean(probs)), 4) if n_kept else None,
        "max_probability": round(float(np.max(probs)), 4) if n_kept else None,
        "note": PATCH_LEVEL_NOTE,
    }
    patches["prob"] = probs
    result.update(heatmap_cells=heat, heatmap=heat_thumb, overlay=viz.overlay_heatmap(thumb, heat_thumb))
    return result


def slide_level_normalizer(ctx: dict, normalizer: MacenkoNormalizer, mode: str = "patch", n: int = 64, seed: int = 0):
    """Macenko source stain vectors estimated once per slide from a mosaic of up to n random tissue
    patches (much more stable than per-patch estimation). Returns (normalizer, description)."""
    rows, cols, s = ctx["rows"], ctx["cols"], ctx["stride"]
    if mode != "slide" or len(rows) == 0:
        return normalizer, "Macenko, per-patch estimate"
    pick = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    with openslide.OpenSlide(ctx["slide_path"]) as slide:
        patches = [read_at_patch_resolution(slide, ctx["plan"], int(cols[i]) * s, int(rows[i]) * s,
                                            PATCH_SIZE, PATCH_SIZE) for i in pick]
    try:
        return normalizer.with_source(mosaic(patches)), f"Macenko, slide-level estimate ({len(pick)} patches)"
    except StainEstimationError:
        return normalizer, "Macenko, per-patch estimate (slide-level estimate failed)"


def run_wsi_inference(slide_path, model, wcfg: dict, device: torch.device | None = None, normalizer=None,
                      amp: bool = True, progress=None) -> dict:
    """Run the pipeline on one slide; with model=None only the model-free steps run.
    `progress(fraction, message)` is an optional callback (used by the Gradio app)."""
    t0 = time.perf_counter()
    report = progress or (lambda frac, msg: None)
    report(0.0, "inspecting slide, thumbnail and tissue segmentation")
    ctx = analyse_slide(slide_path, wcfg)
    report(0.05, f"{len(ctx['rows']):,} tissue patches selected")
    probs, inference_s, stain_mode = None, None, "off"
    if model is not None:
        t_inf = time.perf_counter()
        if normalizer is not None:
            normalizer, stain_mode = slide_level_normalizer(ctx, normalizer, wcfg.get("stain_estimation", "patch"))
        probs = classify_patches(ctx, model, wcfg, device, normalizer, amp, report)
        inference_s = time.perf_counter() - t_inf
    report(0.97, "building heatmap and statistics")
    result = build_result(ctx, probs, wcfg, inference_s, device, stain_mode)
    result["stats"]["total_seconds"] = round(time.perf_counter() - t0, 2)
    report(1.0, "done")
    return result


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    out = np.empty(mask.shape + (3,), np.uint8)
    out[:] = (252, 252, 251)
    out[mask] = (82, 81, 78)
    return out


def result_images(result: dict, contours_thumb=None) -> dict:
    """Display images (uint8 RGB, thumbnail size) for saving or for the Gradio app."""
    images = {"thumbnail": result["thumbnail"], "tissue_mask": mask_to_rgb(result["tissue_mask"]),
              "patch_grid": viz.overlay_cells(result["thumbnail"], result["analysed"])}
    if "heatmap" in result:
        overlay = result["overlay"]
        if contours_thumb:
            overlay = viz.draw_contours(overlay, contours_thumb)
        images.update(heatmap=viz.heatmap_to_rgb(result["heatmap"]), overlay=overlay)
    return images


# ---------------------------------------------------------------------- optional: reference annotations
def load_asap_annotation(xml_path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Polygons (level-0 coordinates) from an ASAP XML file as used by CAMELYON16/17.
    Groups 'Tumor'/'_0'/'_1'/'metastases' -> tumour; 'Exclusion'/'_2' -> cut-outs; others ignored."""
    tumour, exclusion = [], []
    for ann in ET.parse(xml_path).getroot().iter("Annotation"):
        group = (ann.get("PartOfGroup") or "").strip().lower()
        coords = sorted(ann.iter("Coordinate"), key=lambda c: int(c.get("Order")))
        pts = np.array([[float(c.get("X")), float(c.get("Y"))] for c in coords])
        if len(pts) < 3:
            continue
        if group in ("tumor", "tumour", "_0", "_1", "metastases"):
            tumour.append(pts)
        elif group in ("exclusion", "_2"):
            exclusion.append(pts)
    return tumour, exclusion


def compare_with_annotation(result: dict, tumour, exclusion, threshold: float, supersample: int = 4) -> dict:
    """Cell-level agreement between the heatmap and a reference annotation on ONE slide.

    A heatmap cell (= a 32x32 patch-centre region at stride 32) counts as annotated tumour if any part
    of it lies inside a tumour polygon (rasterised at `supersample` sub-cells per cell side), mirroring
    the Kaggle rule "at least one tumour pixel in the centre region". This is a sanity check of the
    pipeline on a single slide, not a validation of detection performance."""
    from evaluate import compute_metrics

    heat, f, cell = result["heatmap_cells"], result["plan"]["f"], result["cell"]
    ncy, ncx = heat.shape
    scale = supersample / (f * cell)
    canvas = np.zeros((ncy * supersample, ncx * supersample), np.uint8)
    cv2.fillPoly(canvas, [np.round(p * scale).astype(np.int32) for p in tumour], 1)
    if exclusion:
        cv2.fillPoly(canvas, [np.round(p * scale).astype(np.int32) for p in exclusion], 0)
    gt = canvas.reshape(ncy, supersample, ncx, supersample).max(axis=(1, 3)).astype(bool)
    analysed = ~np.isnan(heat)
    y, p = gt[analysed], heat[analysed]
    out = {"annotated_tumour_cells_in_analysed_tissue": int(y.sum()), "analysed_cells": int(analysed.sum()),
           "annotated_tumour_cells_outside_analysed_tissue": int((gt & ~analysed).sum())}
    if 0 < y.sum() < len(y):
        m = compute_metrics(y, p, threshold)
        out.update({k: m[k] for k in ("roc_auc", "accuracy", "sensitivity", "specificity", "precision", "f1",
                                      "confusion_matrix")})
        out["annotated_tumour_percent_of_analysed_tissue"] = round(100 * y.mean(), 2)
    out["note"] = ("Single-slide, cell-level comparison against the CAMELYON reference annotation; "
                   "a sanity check of coordinate mapping, not a validation of detection performance.")
    return out


# ---------------------------------------------------------------------- saving and reporting
def save_outputs(result: dict, out_dir: Path, contours_thumb=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = result["stats"]
    images = result_images(result, contours_thumb)
    for name, img in images.items():
        viz.save_rgb(img, out_dir / f"{name}.png")
    (out_dir / "stats.json").write_text(json.dumps(to_builtin(stats), indent=2))
    pt = stats["patches"]
    if "heatmap" in result:
        np.save(out_dir / "heatmap_cells.npy", result["heatmap_cells"])
        result["patches"].to_csv(out_dir / "patch_predictions.csv", index=False)
        p, inf = stats["predictions"], stats["inference"]
        pct = p["tumor_positive_tissue_percent"]
        subtitle = (f"{pt['extracted_tissue_patches']:,} tissue patches, {pt['skipped_background_patches']:,} "
                    f"background positions skipped, inference {inf['inference_seconds']:.0f} s | "
                    f"tumour-positive tissue (patch-level estimate): {pct if pct is not None else 'n/a'}%")
        legend = [viz.legend_square(viz.NEUTRAL, "not analysed (background)")]
        if contours_thumb:
            legend.append(viz.legend_line(viz.ORANGE, "reference tumour annotation"))
        panels = [(images["thumbnail"], "Slide thumbnail"), (images["tissue_mask"], "Tissue mask (Otsu)"),
                  (images["heatmap"], "Tumour-probability heatmap (patch level)"),
                  (images["overlay"], "Heatmap overlay" + (" + annotation" if contours_thumb else ""))]
        viz.plot_wsi_panels(panels, out_dir / "summary.png", stats["slide"]["file"], subtitle, colorbar=True,
                            legend=legend)
    else:
        result["patches"].to_csv(out_dir / "patch_coordinates.csv", index=False)
        r = stats["resolution"]
        subtitle = (f"{pt['extracted_tissue_patches']:,} tissue patches (stride {pt['stride']}), "
                    f"{pt['skipped_background_patches']:,} background positions skipped | "
                    f"read level {r['read_level']}, patch resolution {r['patch_mpp']} um/px")
        panels = [(images["thumbnail"], "Slide thumbnail"), (images["tissue_mask"], "Tissue mask (Otsu)"),
                  (images["patch_grid"], "Centre regions of extracted patches")]
        viz.plot_wsi_panels(panels, out_dir / "summary.png", stats["slide"]["file"], subtitle,
                            legend=[viz.legend_square(viz.BLUE, "analysed 32x32 centre regions")])


def format_stats(stats: dict) -> str:
    s, r, t, pt = (stats[k] for k in ("slide", "resolution", "tissue", "patches"))
    lines = [
        f"Slide            {s['file']} ({s['vendor']}), level 0: {s['level0_dimensions'][0]:,} x "
        f"{s['level0_dimensions'][1]:,} px ({s['physical_size_mm'][0]} x {s['physical_size_mm'][1]} mm)",
        f"Pyramid          {s['level_count']} levels, downsamples {s['level_downsamples']}",
        f"MPP              {s['mpp']} um/px ({s['mpp_source']}); objective power {s['objective_power']}",
        f"Read plan        level {r['read_level']} ({r['read_level_mpp']} um/px) -> patches at {r['patch_mpp']} um/px, "
        f"resampled={r['resampled_after_read']}",
        f"Tissue           {t['tissue_area_mm2']} mm2 (Otsu saturation threshold {t['otsu_threshold']:.0f})",
        f"Patches          {pt['extracted_tissue_patches']:,} extracted, {pt['skipped_background_patches']:,} "
        f"background grid positions skipped (stride {pt['stride']})",
    ]
    if "inference" in stats:
        inf, p = stats["inference"], stats["predictions"]
        lines += [
            f"Inference        {inf['inference_seconds']} s ({inf['patches_per_second']} patches/s) on "
            f"{inf['device']}, TTA={inf['tta']}",
            f"Tumour-positive  {p['tumor_positive_tissue_percent']}% of analysed tissue ({p['positive_patches']:,} "
            f"positive patches) - PATCH-LEVEL ESTIMATE, not a segmentation",
        ]
    lines.append(f"Total time       {stats['total_seconds']} s")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slide", required=True, help="path to a WSI readable by OpenSlide (.svs, .tif, .ndpi, ...)")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. wsi.stride=64")
    parser.add_argument("--out", default=None, help="output directory (default: <wsi.output_dir>/<slide name>)")
    parser.add_argument("--tta", choices=TTA_MODES, default=None)
    parser.add_argument("--mpp", type=float, default=None, help="fallback level-0 MPP if the slide has none")
    parser.add_argument("--annotation", default=None, help="optional ASAP/CAMELYON XML annotation for comparison")
    parser.add_argument("--inspect-only", action="store_true",
                        help="no model: slide inspection, tissue segmentation and patch grid only")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    wcfg = cfg["wsi"]
    if args.tta:
        wcfg["tta"] = args.tta
    if args.mpp:
        wcfg["fallback_mpp"] = args.mpp
    out_dir = Path(args.out) if args.out else Path(wcfg["output_dir"]) / Path(args.slide).stem

    def progress(frac, msg):
        print(f"  [{frac:6.1%}] {msg}", flush=True)

    if args.inspect_only:
        result = run_wsi_inference(args.slide, None, wcfg, progress=progress)
    else:
        device = torch.device("cpu") if args.cpu else get_device()
        model, ckpt = load_checkpoint(args.checkpoint, device)
        # Preprocessing must match training: stain-normalisation settings come from the checkpoint.
        normalizer = MacenkoNormalizer.from_config(ckpt["config"]["stain_norm"], ROOT)
        result = run_wsi_inference(args.slide, model, wcfg, device, normalizer,
                                   amp=ckpt["config"]["train"]["amp"], progress=progress)
        result["stats"]["checkpoint"] = {"path": str(args.checkpoint), "epoch": ckpt["epoch"],
                                         "val_roc_auc": ckpt["metrics"].get("roc_auc")}
    contours = None
    if args.annotation:
        tumour, exclusion = load_asap_annotation(args.annotation)
        tsx, tsy = result["thumb_scale"]
        contours = [p / np.array([tsx, tsy]) for p in tumour]
        if "heatmap_cells" in result:
            result["stats"]["annotation_comparison"] = compare_with_annotation(result, tumour, exclusion,
                                                                               wcfg["threshold"])
    save_outputs(result, out_dir, contours)
    print(format_stats(result["stats"]))
    if "annotation_comparison" in result["stats"]:
        print("Annotation comparison:", json.dumps(to_builtin(result["stats"]["annotation_comparison"]), indent=2))
    print(f"Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
