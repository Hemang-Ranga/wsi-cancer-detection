"""Macenko stain normalisation on synthetic H&E images with known stain vectors."""
from pathlib import Path

import numpy as np
from PIL import Image

from stain_norm import RUIFROK_E, RUIFROK_H, MacenkoNormalizer

ROOT = Path(__file__).resolve().parents[1]


def synthetic_he(seed=0, h_scale=1.0, e_scale=1.0, size=96):
    """Beer-Lambert image from the Ruifrok H&E vectors with random stain concentrations."""
    rng = np.random.default_rng(seed)
    conc = np.stack([rng.gamma(2.0, 0.35, size * size) * h_scale, rng.gamma(2.0, 0.25, size * size) * e_scale])
    od = np.stack([RUIFROK_H, RUIFROK_E], axis=1) @ conc
    return np.clip(240 * np.exp(-od.T), 0, 255).reshape(size, size, 3).astype(np.uint8)


def test_estimate_recovers_known_stain_vectors():
    stains, max_conc = MacenkoNormalizer().estimate(synthetic_he())
    assert stains[:, 0] @ RUIFROK_H > 0.95  # column 0 = haematoxylin
    assert stains[:, 1] @ RUIFROK_E > 0.95  # column 1 = eosin
    assert (max_conc > 0).all()


def test_normalisation_moves_intensity_towards_reference():
    ref, src = synthetic_he(seed=1), synthetic_he(seed=2, h_scale=1.8, e_scale=0.5)  # differently stained
    norm = MacenkoNormalizer().fit(ref)
    out = norm(src)
    assert out.shape == src.shape and out.dtype == np.uint8
    assert np.abs(out.mean((0, 1)) - ref.mean((0, 1))).sum() < np.abs(src.mean((0, 1)) - ref.mean((0, 1))).sum()


def test_background_patch_is_returned_unchanged():
    norm = MacenkoNormalizer().fit(synthetic_he())
    blank = np.full((96, 96, 3), 245, np.uint8)
    assert np.array_equal(norm(blank), blank)


def test_shipped_reference_image_is_usable():
    ref_path = ROOT / "assets" / "macenko_reference.png"
    ref = np.asarray(Image.open(ref_path).convert("RGB"))
    norm = MacenkoNormalizer.from_reference(ref_path)
    assert norm.stain_matrix_ref.shape == (3, 2)
    assert np.abs(norm(ref).astype(int) - ref.astype(int)).mean() < 15  # reference maps (almost) onto itself


def test_reference_json_parameters_match_the_image():
    from_png = MacenkoNormalizer.from_reference(ROOT / "assets" / "macenko_reference.png")
    from_json = MacenkoNormalizer.from_reference(ROOT / "assets" / "macenko_reference.json")
    np.testing.assert_allclose(from_png.stain_matrix_ref, from_json.stain_matrix_ref, atol=1e-6)
    np.testing.assert_allclose(from_png.max_conc_ref, from_json.max_conc_ref, atol=1e-6)


def _edge_cases():
    rng = np.random.default_rng(3)
    low_tissue = np.full((96, 96, 3), 240, np.uint8)
    low_tissue[40:48, 40:48] = (150, 80, 160)  # 64 stained pixels, below the 500-pixel minimum
    single_stain = np.empty((96, 96, 3), np.uint8)
    single_stain[:] = (200, 90, 170)  # one colour -> collinear / degenerate stain vectors
    return {
        "blank_white": np.full((96, 96, 3), 255, np.uint8),
        "blank_glass": np.full((96, 96, 3), 236, np.uint8),
        "all_black": np.zeros((96, 96, 3), np.uint8),
        "low_tissue": low_tissue,
        "single_colour": single_stain,
        "noise": rng.integers(0, 256, (96, 96, 3), dtype=np.uint8),
        "saturated_extremes": rng.choice(np.array([0, 255], np.uint8), (96, 96, 3)),
    }


def test_edge_case_patches_never_crash_and_stay_valid():
    norm = MacenkoNormalizer.from_reference(ROOT / "assets" / "macenko_reference.json")
    for name, img in _edge_cases().items():
        out = norm(img)
        assert out.shape == img.shape and out.dtype == np.uint8, name
    for name in ("blank_white", "blank_glass", "low_tissue", "single_colour"):
        assert np.array_equal(norm(_edge_cases()[name]), _edge_cases()[name]), f"{name} should pass through"


def test_invalid_inputs_are_passed_through():
    norm = MacenkoNormalizer.from_reference(ROOT / "assets" / "macenko_reference.json")
    gray = np.full((96, 96), 128, np.uint8)
    floats = np.random.default_rng(0).random((96, 96, 3))
    rgba = np.full((96, 96, 4), 200, np.uint8)
    for x in (gray, floats, rgba):
        assert norm(x) is x


def test_normalisation_on_real_wsi_patches_is_finite_and_mostly_applied():
    slide = ROOT / "data" / "wsi" / "patient_099_node_4.tif"
    if not slide.exists():
        import pytest
        pytest.skip("CAMELYON17 sample slide not downloaded")
    from stain_norm import slide_patches
    from utils import load_config

    norm = MacenkoNormalizer.from_reference(ROOT / "assets" / "macenko_reference.json")
    patches = [p for _, p in slide_patches(str(slide), load_config(), 200, 0)]
    outs = [norm(p) for p in patches]
    assert all(o.shape == (96, 96, 3) and o.dtype == np.uint8 for o in outs)
    changed = np.mean([not np.array_equal(o, p) for o, p in zip(outs, patches)])
    assert changed > 0.8  # tissue patches are normalised; only degenerate ones fall back
