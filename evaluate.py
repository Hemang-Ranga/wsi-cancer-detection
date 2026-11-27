"""Patch-level evaluation: metrics, figures, and a CLI to evaluate a checkpoint on the validation split.

    python evaluate.py --checkpoint checkpoints/best.pt            # no TTA
    python evaluate.py --checkpoint checkpoints/best.pt --tta d4   # 8-view dihedral TTA

The validation split is rebuilt from the seed/fraction stored in the checkpoint and verified
against the stored fingerprint of the validation ids.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

import viz
from data import build_datasets, ids_fingerprint, make_loader
from model import TTA_MODES, load_checkpoint, normalization_stats, predict_proba
from stain_norm import MacenkoNormalizer
from utils import ROOT, describe_device, get_device, to_builtin


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(int)
    preds = (np.asarray(probs) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    eps = 1e-7
    p = np.clip(probs, eps, 1 - eps)
    return {
        "roc_auc": float(roc_auc_score(labels, probs)),
        "accuracy": float((tp + tn) / len(labels)),
        "sensitivity": float(tp / max(tp + fn, 1)),  # recall of the positive (tumour-in-centre) class
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "bce_loss": float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))),
        "threshold": threshold,
        "n": len(labels),
        "n_positive": int(labels.sum()),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],  # rows = true 0/1, cols = pred 0/1
    }


@torch.no_grad()
def predict_loader(model, loader, device, tta: str = "none", amp: bool = True, channels_last: bool = True):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        probs.append(predict_proba(model, x, tta=tta, amp=amp).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def save_evaluation(metrics: dict, labels, probs, results_dir: Path, suffix: str = "") -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"metrics_val{suffix}.json").write_text(json.dumps(to_builtin(metrics), indent=2))
    tag = f" (TTA: {suffix.split('_tta-')[-1]})" if "_tta-" in suffix else ""
    viz.plot_confusion_matrix(metrics["confusion_matrix"], results_dir / f"confusion_matrix{suffix}.png",
                              title=f"Confusion matrix, validation{tag}")
    fpr, tpr, _ = roc_curve(labels, probs)
    viz.plot_roc(fpr, tpr, metrics["roc_auc"], results_dir / f"roc_curve{suffix}.png",
                 title=f"ROC curve, validation{tag}")


def format_metrics(m: dict) -> str:
    return (f"ROC-AUC {m['roc_auc']:.4f} | acc {m['accuracy']:.4f} | sens {m['sensitivity']:.4f} | "
            f"spec {m['specificity']:.4f} | loss {m['bce_loss']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tta", default=None, choices=TTA_MODES, help="defaults to eval.tta in the config")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    tta = args.tta or cfg["eval"]["tta"]
    results_dir = Path(args.results_dir or cfg["train"]["results_dir"])

    mean, std = normalization_stats(model)
    normalizer = MacenkoNormalizer.from_config(cfg["stain_norm"], ROOT)
    _, val_ds, _, val_df = build_datasets(cfg, mean, std, normalizer)
    if ckpt.get("val_ids_sha1") and ids_fingerprint(val_df["id"]) != ckpt["val_ids_sha1"]:
        raise RuntimeError("Rebuilt validation split differs from the one used in training.")
    workers = cfg["data"]["num_workers"] if args.num_workers is None else args.num_workers
    loader = make_loader(val_ds, cfg["eval"]["batch_size"], workers, shuffle=False)

    print(f"Evaluating {args.checkpoint} (epoch {ckpt['epoch']}) on {len(val_ds):,} validation patches, "
          f"TTA={tta}, device={describe_device(device)}")
    t0 = time.perf_counter()
    probs, labels = predict_loader(model, loader, device, tta=tta, amp=cfg["train"]["amp"])
    metrics = compute_metrics(labels, probs, cfg["eval"]["threshold"])
    metrics.update(checkpoint=str(args.checkpoint), epoch=ckpt["epoch"], tta=tta,
                   inference_seconds=time.perf_counter() - t0, device=describe_device(device))
    suffix = "" if tta == "none" else f"_tta-{tta}"
    save_evaluation(metrics, labels, probs, results_dir, suffix)
    np.save(results_dir / f"val_probs{suffix}.npy", probs.astype(np.float32))
    print(format_metrics(metrics))
    print(f"Saved metrics and figures to {results_dir}")


if __name__ == "__main__":
    main()
