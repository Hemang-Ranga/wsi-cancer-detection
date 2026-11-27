"""End-to-end coordinate-mapping test on a real slide (OpenSlide test data, CMU-1-Small-Region.svs).

A "centre probe" replaces the CNN: its output probability equals the mean intensity of the input's
central 32x32 region. If patches are read from the right place and every prediction is written to the
heatmap cell of its *centre region*, each heatmap cell must equal the mean intensity of that slide region,
measured independently with a direct OpenSlide read.
"""
from pathlib import Path

import cv2
import numpy as np
import openslide
import pytest
import torch

from utils import load_config
from wsi_infer import run_wsi_inference

ROOT = Path(__file__).resolve().parents[1]
SLIDE = ROOT / "data" / "wsi" / "CMU-1-Small-Region.svs"
pytestmark = pytest.mark.skipif(not SLIDE.exists(), reason="download CMU-1-Small-Region.svs (see README)")


class CentreProbe(torch.nn.Module):
    pretrained_cfg = {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}  # inputs stay in [0, 1]

    def forward(self, x):
        c = x[:, :, 32:64, 32:64].mean(dim=(1, 2, 3)).clamp(1e-4, 1 - 1e-4)
        return torch.logit(c)[:, None]


def _wcfg(**kw):
    wcfg = load_config()["wsi"]
    wcfg.update({"num_workers": 0, "read_threads": 2, "batch_size": 128, "tta": "none", **kw})
    return wcfg


def test_inspect_only_mode_runs_without_model():
    result = run_wsi_inference(SLIDE, None, _wcfg())
    stats = result["stats"]
    assert stats["slide"]["mpp"] == pytest.approx(0.499, abs=1e-3)
    assert stats["resolution"]["resampled_after_read"]
    assert stats["patches"]["extracted_tissue_patches"] > 0
    assert stats["patches"]["extracted_tissue_patches"] + stats["patches"]["skipped_background_patches"] == \
        stats["patches"]["grid_positions"]
    assert "predictions" not in stats


@pytest.mark.parametrize("read_threads", [0, 2])
def test_predictions_land_on_their_centre_regions(read_threads):
    result = run_wsi_inference(SLIDE, CentreProbe(), _wcfg(read_threads=read_threads), torch.device("cpu"), amp=False)
    heat, patches = result["heatmap_cells"], result["patches"]
    f = result["plan"]["f"]
    rng = np.random.default_rng(0)
    sample = patches.iloc[rng.choice(len(patches), size=min(60, len(patches)), replace=False)]
    size = int(round(32 * f))
    errors, shifted = [], []
    with openslide.OpenSlide(str(SLIDE)) as slide:
        for r in sample.itertuples():
            region = np.asarray(slide.read_region((r.centre_x_level0, r.centre_y_level0), 0, (size, size)))[..., :3]
            expected = cv2.resize(region, (32, 32), interpolation=cv2.INTER_AREA).mean() / 255
            errors.append(abs(heat[r.row + 1, r.col + 1] - expected))  # stride 32: centre = cell (row+1, col+1)
            if r.row + 2 < heat.shape[0] and not np.isnan(heat[r.row + 2, r.col + 1]):
                shifted.append(abs(heat[r.row + 2, r.col + 1] - expected))  # neighbouring cell (wrong mapping)
    assert np.median(errors) < 0.01
    assert np.median(shifted) > 3 * np.median(errors)


def test_patch_level_statistics_are_consistent():
    wcfg = _wcfg(threshold=0.7)
    result = run_wsi_inference(SLIDE, CentreProbe(), wcfg, torch.device("cpu"), amp=False)
    p = result["stats"]["predictions"]
    probs = result["patches"]["prob"].to_numpy()
    assert p["positive_patches"] == int((probs >= 0.7).sum())
    # stride 32: one cell per patch, so the cell-based percentage equals the patch-based one
    assert p["tumor_positive_tissue_percent"] == pytest.approx(p["positive_patch_percent"], abs=0.01)
    assert "not a pixel-accurate" in p["note"]
