"""CPU smoke test of the training/evaluation/Grad-CAM CLIs on a tiny synthetic dataset in Kaggle format.

This checks that the code runs end to end and that a checkpoint written by train.py is accepted by
evaluate.py, gradcam.py and the local WSI pipeline. It does not train a useful model (random weights,
no ImageNet download, a handful of steps on synthetic images) and it never uses the GPU (--cpu flags plus CUDA_VISIBLE_DEVICES=-1).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SLIDE = ROOT / "data" / "wsi" / "CMU-1-Small-Region.svs"
pytestmark = pytest.mark.slow


def _run(*args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")  # hide GPUs ("" is dropped on Windows)
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    rng = np.random.default_rng(0)
    (tmp / "train").mkdir()
    ids, labels = [], []
    for i in range(48):
        label = i % 2
        img = rng.integers(150, 230, (96, 96, 3), dtype=np.uint8)
        if label:  # darker, more purple centre for "positive" patches
            img[32:64, 32:64] = (110, 60, 140)
        pid = f"{i:040x}"
        Image.fromarray(img).save(tmp / "train" / f"{pid}.tif")
        ids.append(pid)
        labels.append(label)
    pd.DataFrame({"id": ids, "label": labels}).to_csv(tmp / "train_labels.csv", index=False)
    return tmp


def _overrides(tmp, epochs):
    return ["--set", f"data.root={tmp.as_posix()}", "data.num_workers=0", "data.val_fraction=0.25",
            f"train.epochs={epochs}", "train.batch_size=8", "eval.batch_size=16", "model.pretrained=false",
            f"train.checkpoint_dir={(tmp / 'ckpt').as_posix()}", f"train.results_dir={(tmp / 'res').as_posix()}",
            "train.log_every=2"]


def test_train_resume_evaluate_gradcam_and_wsi(run_dir):
    out = _run("train.py", "--cpu", *_overrides(run_dir, 1))
    assert "Device: CPU" in out and "Best checkpoint (epoch 1)" in out
    for f in ["ckpt/best.pt", "ckpt/last.pt", "res/history.csv", "res/training_curves.png",
              "res/metrics_val.json", "res/confusion_matrix.png", "res/roc_curve.png"]:
        assert (run_dir / f).exists(), f

    out = _run("train.py", "--cpu", "--resume", str(run_dir / "ckpt" / "last.pt"), *_overrides(run_dir, 2))
    assert "Device: CPU" in out and "Resumed from" in out and "Epoch 2/2" in out
    assert len(pd.read_csv(run_dir / "res" / "history.csv")) == 2

    _run("evaluate.py", "--checkpoint", str(run_dir / "ckpt" / "best.pt"), "--tta", "d4", "--num-workers", "0", "--cpu")
    assert (run_dir / "res" / "metrics_val_tta-d4.json").exists()

    _run("gradcam.py", "--checkpoint", str(run_dir / "ckpt" / "best.pt"), "--source", "val", "--n", "2", "--cpu")
    assert (run_dir / "res" / "gradcam_val_samples.png").exists()

    if SLIDE.exists():  # the training checkpoint format is accepted by the local WSI pipeline
        out_dir = run_dir / "wsi"
        _run("wsi_infer.py", "--slide", str(SLIDE), "--checkpoint", str(run_dir / "ckpt" / "best.pt"),
             "--out", str(out_dir), "--cpu", "--set", "wsi.batch_size=64")
        for f in ["summary.png", "heatmap.png", "overlay.png", "stats.json", "patch_predictions.csv"]:
            assert (out_dir / f).exists(), f
        _run("gradcam.py", "--checkpoint", str(run_dir / "ckpt" / "best.pt"), "--source", "wsi", "--slide",
             str(SLIDE), "--predictions", str(out_dir / "patch_predictions.csv"), "--n", "2", "--cpu")
        assert (out_dir / "gradcam_wsi_patches.png").exists()
