"""All figure generation (matplotlib + NumPy), with one consistent visual style.

Colour rules: categorical series use fixed slots (blue = train / primary, orange = validation /
annotation); magnitudes (probabilities, Grad-CAM, counts) use a single-hue light->dark blue ramp -
never a rainbow colormap.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"  # "no data" (background / not analysed)
BLUE = "#2a78d6"  # categorical slot 1
ORANGE = "#eb6834"  # categorical slot 2
AQUA = "#1baf7a"  # categorical slot 3
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


apply_style()


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- training / evaluation
def plot_history(history, path) -> None:
    """history: DataFrame with epoch, train_loss, val_loss, val_auc, val_accuracy, val_sensitivity,
    val_specificity. One measure family per panel (no dual axes)."""
    ep = history["epoch"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)

    ax = axes[0]
    for col, color, label in (("train_loss", BLUE, "train"), ("val_loss", ORANGE, "validation")):
        ax.plot(ep, history[col], color=color, marker="o", label=label)
    ax.set(title="Binary cross-entropy loss", xlabel="epoch", ylabel="loss")
    ax.legend(loc="best")

    ax = axes[1]
    ax.plot(ep, history["val_auc"], color=BLUE, marker="o")
    ax.set(title="Validation ROC-AUC", xlabel="epoch", ylabel="ROC-AUC")

    ax = axes[2]
    for col, color, label in (("val_accuracy", BLUE, "accuracy"), ("val_sensitivity", ORANGE, "sensitivity"),
                              ("val_specificity", AQUA, "specificity")):
        ax.plot(ep, history[col], color=color, marker="o", label=label)
    ax.set(title="Validation metrics at threshold 0.5", xlabel="epoch", ylabel="value")
    ax.legend(loc="best")
    for ax in axes:
        ax.set_xticks(ep)
    _save(fig, path)


def plot_confusion_matrix(cm, path, title="Confusion matrix (validation)") -> None:
    cm = np.asarray(cm)
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), constrained_layout=True)
    ax.imshow(row_pct, cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        color = "#ffffff" if row_pct[i, j] > 0.55 else INK
        ax.text(j, i, f"{v:,}\n{row_pct[i, j]:.1%} of row", ha="center", va="center", color=color, fontsize=10)
    names = ["negative (0)", "positive (1)"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set(xlabel="predicted", ylabel="true label", title=title)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, path)


def plot_roc(fpr, tpr, auc, path, title="ROC curve (validation)") -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.4), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.0)
    ax.text(0.62, 0.55, "chance", color=MUTED, fontsize=9, rotation=40)
    ax.plot(fpr, tpr, color=BLUE)
    ax.text(0.40, 0.12, f"ROC-AUC = {auc:.4f}", color=INK, fontsize=11)
    ax.set(xlabel="false-positive rate (1 - specificity)", ylabel="true-positive rate (sensitivity)",
           title=title, xlim=(0, 1), ylim=(0, 1.01))
    ax.set_aspect("equal")
    _save(fig, path)


def plot_stain_normalization(reference, originals, normalized, path, caption: str = "") -> None:
    n = len(originals)
    if reference is not None:
        fig = plt.figure(figsize=(1.7 * n + 4.0, 4.2), constrained_layout=True)
        sub_ref, sub_pairs = fig.subfigures(1, 2, width_ratios=[3.6, 1.7 * n])
        ax = sub_ref.subplots()
        ax.imshow(reference)
        ax.set_title("reference (mosaic)", fontsize=9, loc="left")
        ax.axis("off")
    else:
        fig = sub_pairs = plt.figure(figsize=(1.7 * n, 4.2), constrained_layout=True)
    axes = sub_pairs.subplots(2, n, squeeze=False)
    for k in range(n):
        axes[0, k].imshow(originals[k], interpolation="nearest")
        axes[1, k].imshow(normalized[k], interpolation="nearest")
    for a in axes.ravel():
        a.axis("off")
    axes[0, 0].set_title("original", fontsize=9, loc="left")
    axes[1, 0].set_title("Macenko-normalised" + (f" ({caption})" if caption else ""), fontsize=9, loc="left")
    _save(fig, path)


# ---------------------------------------------------------------------- whole-slide images
def heatmap_to_rgb(heat: np.ndarray) -> np.ndarray:
    """Probability map (NaN = not analysed) -> uint8 RGB using the sequential ramp."""
    rgb = SEQ_CMAP(np.nan_to_num(heat, nan=0.0))[..., :3]
    rgb[np.isnan(heat)] = to_rgb(NEUTRAL)
    return (rgb * 255).astype(np.uint8)


def overlay_heatmap(thumb: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Blend the heatmap over a desaturated thumbnail; opacity grows with the probability so that
    high-probability regions stand out while low-probability tissue stays visible."""
    gray = thumb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    base = np.repeat((0.35 * 255 + 0.65 * gray)[..., None], 3, axis=2)
    color = SEQ_CMAP(np.nan_to_num(heat, nan=0.0))[..., :3] * 255
    alpha = np.where(np.isnan(heat), 0.0, 0.25 + 0.6 * np.nan_to_num(heat, nan=0.0))[..., None]
    return (base * (1 - alpha) + color * alpha).astype(np.uint8)


def draw_contours(rgb: np.ndarray, contours: list[np.ndarray], color=ORANGE, thickness: int = 2) -> np.ndarray:
    import cv2

    out = rgb.copy()
    c = tuple(int(v * 255) for v in to_rgb(color))
    cv2.polylines(out, [np.round(p).astype(np.int32) for p in contours], True, c, thickness, cv2.LINE_AA)
    return out


def overlay_cells(thumb: np.ndarray, cells: np.ndarray, color=BLUE, alpha: float = 0.45) -> np.ndarray:
    """Tint the pixels in the boolean map `cells` over a desaturated thumbnail."""
    gray = thumb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    out = np.repeat((0.35 * 255 + 0.65 * gray)[..., None], 3, axis=2)
    out[cells] = out[cells] * (1 - alpha) + np.array(to_rgb(color)) * 255 * alpha
    return out.astype(np.uint8)


def _grid_for(n: int, h: int, w: int) -> tuple[int, int]:
    """Choose rows x cols for n equally sized panels so the figure is roughly 3:2."""
    options = [(r, -(-n // r)) for r in range(1, n + 1) if r * -(-n // r) == n]  # no empty panels
    return min(options, key=lambda rc: abs(np.log((rc[1] * w) / (rc[0] * h) / 1.5)))


def plot_wsi_panels(panels, path, title: str, subtitle: str = "", colorbar: bool = False,
                    legend: list | None = None) -> None:
    """panels: list of (rgb image, panel title), all with the thumbnail's shape."""
    h, w = panels[0][0].shape[:2]
    rows, cols = _grid_for(len(panels), h, w)
    width = 13.0
    fig, axes = plt.subplots(rows, cols, figsize=(width, width * rows * h / (cols * w) + 1.0 + 0.5 * colorbar),
                             constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (img, t) in zip(axes, panels):
        ax.imshow(img, interpolation="antialiased")
        ax.set_title(t, loc="left")
    if colorbar:
        sm = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=plt.Normalize(0, 1))
        cbar = fig.colorbar(sm, ax=axes.tolist(), orientation="horizontal", fraction=0.035, pad=0.01,
                            aspect=60, shrink=0.6)
        cbar.set_label("P(tumour in the central 32x32 region of the patch)", color=INK2)
        cbar.outline.set_visible(False)
    if legend:
        fig.legend(handles=legend, loc="outside lower center", ncol=len(legend), fontsize=9)
    fig.suptitle(title + (f"\n{subtitle}" if subtitle else ""), color=INK, fontsize=12)
    _save(fig, path)


def legend_square(color, label):
    return Line2D([], [], color=color, marker="s", linestyle="", markersize=10, label=label)


def legend_line(color, label):
    return Line2D([], [], color=color, linewidth=2, label=label)


def save_rgb(rgb: np.ndarray, path) -> None:
    from PIL import Image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


# ---------------------------------------------------------------------- Grad-CAM
def cam_overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    base = np.repeat((0.35 * 255 + 0.65 * gray)[..., None], 3, axis=2)
    color = SEQ_CMAP(cam)[..., :3] * 255
    a = alpha * cam[..., None]
    return (base * (1 - a) + color * a).astype(np.uint8)


def plot_gradcam_grid(images, cams: dict, titles, path, suptitle: str) -> None:
    """images: list of uint8 96x96x3; cams: {layer_name: list of (96, 96) maps in [0, 1]}."""
    import matplotlib.patches as mpatches

    n, rows = len(images), 1 + len(cams)
    fig, axes = plt.subplots(rows, n, figsize=(1.6 * n + 1.4, 1.6 * rows + 0.8), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for j, img in enumerate(images):
        axes[0, j].imshow(img, interpolation="nearest")
        axes[0, j].add_patch(mpatches.Rectangle((31.5, 31.5), 32, 32, fill=False, edgecolor=ORANGE, linewidth=1.5))
        axes[0, j].set_title(titles[j], fontsize=8, color=INK2)
        for r, (layer, maps) in enumerate(cams.items(), start=1):
            axes[r, j].imshow(cam_overlay(img, maps[j]), interpolation="bilinear")
    for r, layer in enumerate(["input patch\n(orange = 32x32\nlabel region)"] + [f"Grad-CAM\n{k}" for k in cams], start=0):
        axes[r, 0].set_ylabel(layer, fontsize=8, color=INK2, rotation=0, ha="right", va="center", labelpad=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(suptitle, color=INK, fontsize=11)
    _save(fig, path)
