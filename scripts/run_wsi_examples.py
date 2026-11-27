"""Regenerate the whole-slide figures used in the README with a trained checkpoint.

    python scripts/run_wsi_examples.py --checkpoint checkpoints/best.pt

For every sample slide present in data/wsi/ this runs wsi_infer.py (with the CAMELYON17 annotation when
available) and Grad-CAM on the slide's highest- and low-probability patches, writing to results/wsi/<slide>/.
Afterwards run `python scripts/update_readme_results.py` to refresh the README results section.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ["patient_099_node_4.tif", "patient_099_node_3.tif", "CMU-1.svs", "CMU-1-Small-Region.svs"]


def run(*args) -> None:
    print("$ python", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tta", default="none", choices=["none", "flips", "d4"])
    args = parser.parse_args()
    if not (ROOT / args.checkpoint).exists():
        raise SystemExit(f"{args.checkpoint} not found - train with train_kaggle.ipynb first (see README).")
    for name in SLIDES:
        slide = ROOT / "data" / "wsi" / name
        if not slide.exists():
            print(f"skip {name} (not downloaded)")
            continue
        out = ROOT / "results" / "wsi" / slide.stem
        cmd = ["wsi_infer.py", "--slide", slide, "--checkpoint", args.checkpoint, "--out", out, "--tta", args.tta]
        xml = slide.with_suffix(".xml")
        if xml.exists():
            cmd += ["--annotation", xml]
        run(*cmd)
        run("gradcam.py", "--checkpoint", args.checkpoint, "--source", "wsi", "--slide", slide,
            "--predictions", out / "patch_predictions.csv", "--n", "4")


if __name__ == "__main__":
    main()
