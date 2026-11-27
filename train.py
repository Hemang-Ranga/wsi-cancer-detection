"""Fine-tune an ImageNet-pretrained ResNet-50 on the Kaggle Histopathologic Cancer Detection patches.

    python train.py                                  # full run with config.yaml
    python train.py --set data.subset=5000 train.epochs=1    # quick smoke test
    python train.py --resume checkpoints/last.pt     # continue an interrupted run (e.g. Colab)

Outputs
    checkpoints/last.pt, checkpoints/best.pt (best validation ROC-AUC)
    results/history.csv, results/training_curves.png
    results/metrics_val.json, results/confusion_matrix.png, results/roc_curve.png  (best checkpoint)
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

import viz
from data import build_datasets, ids_fingerprint, make_loader
from evaluate import compute_metrics, format_metrics, predict_loader, save_evaluation
from model import build_model, load_checkpoint, normalization_stats, save_checkpoint
from stain_norm import MacenkoNormalizer
from utils import ROOT, describe_device, get_device, load_config, seed_everything


def cosine_with_warmup(total_steps: int, warmup_steps: int):
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return schedule


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion, device, cfg, epoch) -> float:
    tcfg = cfg["train"]
    model.train()
    running, seen, t0 = 0.0, 0, time.perf_counter()
    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        if tcfg["channels_last"]:
            x = x.contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(x).squeeze(1)
        loss = criterion(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running += loss.item() * len(y)
        seen += len(y)
        if step % tcfg["log_every"] == 0 or step == len(loader):
            rate = seen / (time.perf_counter() - t0)
            print(f"  epoch {epoch} step {step}/{len(loader)} loss {running / seen:.4f} "
                  f"lr {scheduler.get_last_lr()[0]:.2e} {rate:.0f} img/s", flush=True)
    return running / seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.epochs=3")
    parser.add_argument("--resume", default=None, help="path to last.pt to resume from")
    parser.add_argument("--cpu", action="store_true", help="force CPU (tests only; training is meant for a GPU)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    tcfg = cfg["train"]
    seed_everything(cfg["seed"])
    device = torch.device("cpu") if args.cpu else get_device()
    ckpt_dir, results_dir = Path(tcfg["checkpoint_dir"]), Path(tcfg["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg["model"]["name"], cfg["model"]["pretrained"], cfg["model"]["drop_rate"]).to(device)
    if tcfg["channels_last"]:
        model.to(memory_format=torch.channels_last)
    mean, std = normalization_stats(model)
    normalizer = MacenkoNormalizer.from_config(cfg["stain_norm"], ROOT)
    train_ds, val_ds, train_df, val_df = build_datasets(cfg, mean, std, normalizer)
    nw = cfg["data"]["num_workers"]
    train_loader = make_loader(train_ds, tcfg["batch_size"], nw, shuffle=True, seed=cfg["seed"])
    val_loader = make_loader(val_ds, cfg["eval"]["batch_size"], nw, shuffle=False)
    val_fp = ids_fingerprint(val_df["id"])
    print(f"Device: {describe_device(device)} | train {len(train_ds):,} "
          f"({train_df['label'].mean():.1%} positive) | val {len(val_ds):,} ({val_df['label'].mean():.1%} positive) "
          f"| stain_norm={'on' if normalizer else 'off'}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    total_steps = tcfg["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_with_warmup(total_steps, int(tcfg["warmup_epochs"] * len(train_loader))))
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg["amp"] and device.type == "cuda")
    criterion = nn.BCEWithLogitsLoss()

    start_epoch, best_auc, history = 1, -1.0, []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_auc, history = state["epoch"] + 1, state["best_auc"], state["history"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, criterion, device, cfg, epoch)
        train_time = time.perf_counter() - t0
        probs, labels = predict_loader(model, val_loader, device, amp=tcfg["amp"], channels_last=tcfg["channels_last"])
        m = compute_metrics(labels, probs, cfg["eval"]["threshold"])
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": m["bce_loss"], "val_auc": m["roc_auc"],
               "val_accuracy": m["accuracy"], "val_sensitivity": m["sensitivity"],
               "val_specificity": m["specificity"], "lr_end": scheduler.get_last_lr()[0],
               "train_seconds": train_time, "epoch_seconds": time.perf_counter() - t0}
        history.append(row)
        pd.DataFrame(history).to_csv(results_dir / "history.csv", index=False)
        print(f"Epoch {epoch}/{tcfg['epochs']}: train loss {train_loss:.4f} | val {format_metrics(m)} "
              f"| {row['epoch_seconds']:.0f}s", flush=True)

        extra = {"val_ids_sha1": val_fp, "history": history}
        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]
            save_checkpoint(ckpt_dir / "best.pt", model, cfg, epoch, m, **extra)
        save_checkpoint(ckpt_dir / "last.pt", model, cfg, epoch, m, best_auc=best_auc,
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(), **extra)

    viz.plot_history(pd.DataFrame(history), results_dir / "training_curves.png")

    # Final evaluation of the best checkpoint (no TTA); TTA evaluation: see evaluate.py.
    best_model, best_ckpt = load_checkpoint(ckpt_dir / "best.pt", device)
    probs, labels = predict_loader(best_model, val_loader, device, amp=tcfg["amp"], channels_last=tcfg["channels_last"])
    metrics = compute_metrics(labels, probs, cfg["eval"]["threshold"])
    metrics.update(checkpoint=str(ckpt_dir / "best.pt"), epoch=best_ckpt["epoch"], tta="none",
                   device=describe_device(device))
    save_evaluation(metrics, labels, probs, results_dir)
    print(f"Best checkpoint (epoch {best_ckpt['epoch']}): {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
