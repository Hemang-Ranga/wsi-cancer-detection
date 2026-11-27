"""scripts/update_readme_results.py fills the README only from result files (synthetic files here)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import compute_metrics

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("update_readme_results", ROOT / "scripts" / "update_readme_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_results_section_is_generated_from_files(tmp_path):
    script = _load_script()
    script.ROOT, script.RES = tmp_path, tmp_path / "results"
    res = tmp_path / "results"
    (res / "wsi" / "slideA").mkdir(parents=True)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.6 * y + 0.4 * rng.random(200), 0, 1)
    for suffix, tta in (("", "none"), ("_tta-d4", "d4")):
        m = compute_metrics(y, p)
        m.update(checkpoint="checkpoints/best.pt", epoch=3, tta=tta)
        (res / f"metrics_val{suffix}.json").write_text(json.dumps(m))
    pd.DataFrame({"epoch": [1, 2], "train_loss": [0.5, 0.4], "val_loss": [0.45, 0.4], "val_auc": [0.9, 0.95],
                  "val_accuracy": [0.8, 0.85], "epoch_seconds": [100, 101]}).to_csv(res / "history.csv", index=False)
    stats = {"slide": {"file": "slideA.tif"}, "resolution": {"patch_mpp": 1.0},
             "patches": {"extracted_tissue_patches": 10, "skipped_background_patches": 5},
             "inference": {"inference_seconds": 1.0, "patches_per_second": 10.0, "device": "GPU", "tta": "none"},
             "predictions": {"tumor_positive_tissue_percent": 12.5},
             "annotation_comparison": {"roc_auc": 0.9, "sensitivity": 0.8, "specificity": 0.7,
                                       "annotated_tumour_percent_of_analysed_tissue": 10.0}}
    (res / "wsi" / "slideA" / "stats.json").write_text(json.dumps(stats))
    (tmp_path / "README.md").write_text("intro\n<!-- RESULTS:START -->\nstale\n<!-- RESULTS:END -->\noutro\n")

    script.main()
    text = (tmp_path / "README.md").read_text()
    assert "stale" not in text and text.startswith("intro") and text.rstrip().endswith("outro")
    assert f"{m['roc_auc']:.4f}" in text and "D4 TTA (8 views)" in text
    assert "slideA.tif" in text and "12.5 %" in text and "Patch-level estimate" in text
    assert "Pending" in text  # no Grad-CAM figures were provided
