"""Execute train_kaggle.ipynb end to end on CPU against a tiny synthetic dataset laid out like the Kaggle input.

Only the configuration cell is changed (tiny epochs/batches, no GPU requirement, no ImageNet download,
temporary input/working directories); every other cell runs exactly as on Kaggle. This verifies the
notebook logic and that its exported checkpoint loads in the local pipeline - not training quality.
"""
import os
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def test_notebook_runs_and_exports_loadable_checkpoint(tmp_path, monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    data = tmp_path / "input" / "competitions" / "histopathologic-cancer-detection"  # nested mount layout
    (data / "train").mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = []
    for i in range(48):
        img = rng.integers(150, 230, (96, 96, 3), dtype=np.uint8)
        if i % 2:
            img[32:64, 32:64] = (110, 60, 140)
        Image.fromarray(img).save(data / "train" / f"{i:040x}.tif")
        rows.append({"id": f"{i:040x}", "label": i % 2})
    pd.DataFrame(rows).to_csv(data / "train_labels.csv", index=False)
    working = tmp_path / "working"
    working.mkdir()

    nb = nbformat.read(ROOT / "train_kaggle.ipynb", as_version=4)
    config_cells = [c for c in nb.cells if c.cell_type == "code" and "# ---- run configuration" in c.source]
    assert len(config_cells) == 1
    config_cells[0].source += f"""
# ---- test overrides (CPU, tiny synthetic data) ----
EPOCHS = 1
BATCH_SIZE = 8
NUM_WORKERS = 0
SANITY_SUBSET = 24
REQUIRE_GPU = False
EXTRA_OVERRIDES = ["model.pretrained=false", "eval.batch_size=16", "data.val_fraction=0.25", "train.log_every=2"]
KAGGLE_INPUT = "{(tmp_path / 'input').as_posix()}"
KAGGLE_WORKING = "{working.as_posix()}"
import torch
assert not torch.cuda.is_available(), "the notebook test must not use the local GPU"
"""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # inherited by the kernel and its subprocesses
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()

    out = working / "wsi_cancer_outputs.zip"
    assert out.exists()
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        for f in ["checkpoints/best.pt", "results/history.csv", "results/metrics_val.json",
                  "results/metrics_val_tta-flips.json", "results/metrics_val_tta-d4.json",
                  "results/confusion_matrix.png", "results/roc_curve.png", "results/training_curves.png",
                  "results/gradcam_val_samples.png", "results/stain_normalization_examples.png",
                  "results/kaggle_run_manifest.json"]:
            assert f in names, f
        zf.extract("checkpoints/best.pt", tmp_path / "local")

    from model import load_checkpoint  # the exported checkpoint loads in the local pipeline
    model, ckpt = load_checkpoint(tmp_path / "local" / "checkpoints" / "best.pt")
    assert ckpt["model_name"] == "resnet50.a1_in1k" and ckpt["epoch"] == 1
    assert os.fspath(ckpt["config"]["stain_norm"]["reference"]).endswith("macenko_reference.json")
