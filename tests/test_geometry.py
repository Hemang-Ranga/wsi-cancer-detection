"""Unit tests for patch-grid / heatmap geometry, label-preserving augmentation and tissue masking."""
import numpy as np
import pytest
import torch

from data import CENTER_OFFSET, CENTER_SIZE, RandomDihedral
from model import dihedral_views
from wsi_infer import (accumulate_heatmap, centre_tissue_fraction, heatmap_cell_size, heatmap_to_thumbnail,
                       make_tiles, otsu_tissue_mask, patch_grid_shape)

C = slice(CENTER_OFFSET, CENTER_OFFSET + CENTER_SIZE)


def test_stride32_each_patch_maps_to_its_centre_cell():
    rows, cols = np.array([0, 0, 3]), np.array([0, 5, 2])
    heat = accumulate_heatmap(rows, cols, np.array([0.1, 0.5, 0.9], np.float32), 32, (10, 10))
    # patch (r, c) covers grid px [32c, 32c + 96); its label region [32c + 32, 32c + 64) is cell c + 1
    assert heat[1, 1] == pytest.approx(0.1)
    assert heat[1, 6] == pytest.approx(0.5)
    assert heat[4, 3] == pytest.approx(0.9)
    assert np.isnan(heat).sum() == 100 - 3


def test_stride64_leaves_gaps_and_stride16_averages_overlaps():
    heat = accumulate_heatmap(np.array([0, 0]), np.array([0, 1]), np.array([0.2, 0.6], np.float32), 64, (4, 6))
    assert heat[1, 1] == pytest.approx(0.2) and heat[1, 3] == pytest.approx(0.6) and np.isnan(heat[1, 2])
    heat = accumulate_heatmap(np.array([0, 0]), np.array([0, 1]), np.array([0.2, 0.6], np.float32), 16, (8, 8))
    # 16-px cells: patch 0's centre covers cells 2-3, patch 1's covers 3-4 -> cell 3 is their mean
    assert heat[2, 2] == pytest.approx(0.2) and heat[2, 3] == pytest.approx(0.4) and heat[2, 4] == pytest.approx(0.6)
    assert heat[3, 3] == pytest.approx(0.4) and np.isnan(heat[4, 3])


@pytest.mark.parametrize("stride", [0, 20, 33])
def test_invalid_stride_rejected(stride):
    with pytest.raises(ValueError):
        heatmap_cell_size(stride)


def test_patch_grid_stays_inside_slide():
    nx, ny, wp, hp = patch_grid_shape(1000, 500, f=2.0, stride=32)
    assert (wp, hp) == (500, 250)
    assert (nx - 1) * 32 + 96 <= wp < nx * 32 + 96
    assert (ny - 1) * 32 + 96 <= hp < ny * 32 + 96


def test_centre_tissue_fraction_measures_the_label_region():
    mask = np.zeros((200, 300), bool)
    mask[:, 64:96] = True  # tissue only in level-0 columns [64, 96)
    frac = centre_tissue_fraction(mask, 1.0, 1.0, 1.0, nx=3, ny=2, stride=32)
    # centre regions: col 0 -> [32, 64), col 1 -> [64, 96), col 2 -> [96, 128)
    np.testing.assert_allclose(frac, [[0, 1, 0], [0, 1, 0]])


def test_heatmap_to_thumbnail_mapping():
    heat = np.arange(12, dtype=np.float32).reshape(3, 4)  # 32-px cells, f = 2 -> 64 level-0 px per cell
    thumb = heatmap_to_thumbnail(heat, (6, 8), sx=32, sy=32, f=2.0, cell=32)  # 2 thumbnail px per cell
    assert thumb[0, 0] == 0 and thumb[0, 2] == 1 and thumb[2, 0] == 4 and thumb[5, 7] == 11


def test_make_tiles_covers_every_patch_exactly_once():
    rows, cols = np.nonzero(np.random.default_rng(0).random((50, 70)) > 0.6)
    tiles = make_tiles(rows, cols, 16)
    assert sorted(np.concatenate([t[4] for t in tiles]).tolist()) == list(range(len(rows)))
    for r0, c0, nr, nc, ix in tiles:
        assert nr <= 16 and nc <= 16
        assert (rows[ix] >= r0).all() and (rows[ix] < r0 + nr).all()
        assert (cols[ix] >= c0).all() and (cols[ix] < c0 + nc).all()


def _centre_only(n=2):
    x = torch.zeros(n, 3, 96, 96)
    x[..., C, C] = torch.rand(n, 3, CENTER_SIZE, CENTER_SIZE) + 0.1
    return x


@pytest.mark.parametrize("mode,n_views", [("none", 1), ("flips", 4), ("d4", 8)])
def test_tta_views_map_label_region_onto_itself(mode, n_views):
    x = _centre_only()
    views = list(dihedral_views(x, mode))
    assert len(views) == n_views
    for v in views:
        outside = v.clone()
        outside[..., C, C] = 0
        assert outside.abs().sum() == 0  # nothing moved out of the centre region
        assert torch.isclose(v[..., C, C].sum(), x[..., C, C].sum())


def test_training_augmentation_preserves_label_region():
    torch.manual_seed(0)
    aug = RandomDihedral()
    for _ in range(20):
        x = _centre_only(1)[0]
        y = aug(x)
        outside = y.clone()
        outside[..., C, C] = 0
        assert outside.abs().sum() == 0


def test_otsu_mask_separates_tissue_from_glass():
    img = np.full((120, 120, 3), 235, np.uint8)  # bright, unsaturated glass
    img[20:100, 20:100] = (190, 100, 170)  # saturated pink/purple "tissue"
    mask, _ = otsu_tissue_mask(img, min_saturation=15)
    assert mask[60, 60] and not mask[5, 5]
    assert abs(int(mask.sum()) - 80 * 80) < 400
