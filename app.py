"""Gradio demo: upload a whole-slide image, run patch-level tumour inference, inspect the results.

    python app.py --checkpoint checkpoints/best.pt            # http://127.0.0.1:7860

Research/education demo only - not a medical device and not validated for diagnosis.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import openslide

from model import TTA_MODES, load_checkpoint
from stain_norm import MacenkoNormalizer
from utils import ROOT, describe_device, get_device, load_config
from wsi_infer import PATCH_LEVEL_NOTE, result_images, run_wsi_inference

SLIDE_TYPES = [".svs", ".tif", ".tiff", ".ndpi", ".scn", ".svslide", ".bif", ".vms"]
DISCLAIMER = (
    "**Research and education demo - not for clinical use.** The model predicts, for each 96x96 patch at "
    "~0.97 um/px, whether the patch's *central 32x32 region* contains tumour (Kaggle/PCam label definition). "
    "The heatmap and the tumour-positive percentage are patch-level estimates, not a pixel-accurate segmentation."
)


def stats_markdown(stats: dict) -> str:
    s, r, t, pt = stats["slide"], stats["resolution"], stats["tissue"], stats["patches"]
    inf, p = stats["inference"], stats["predictions"]
    rows = [
        ("Slide", f"{s['file']} ({s['vendor']})"),
        ("Level-0 size", f"{s['level0_dimensions'][0]:,} x {s['level0_dimensions'][1]:,} px "
                         f"({s['physical_size_mm'][0]} x {s['physical_size_mm'][1]} mm)"),
        ("Pyramid", f"{s['level_count']} levels, downsamples {s['level_downsamples']}"),
        ("Level-0 MPP", f"{s['mpp']} um/px ({s['mpp_source']})"),
        ("Read plan", f"level {r['read_level']} ({r['read_level_mpp']} um/px) -> patches at {r['patch_mpp']} um/px"
                      f"{' (resampled)' if r['resampled_after_read'] else ''}"),
        ("Tissue area (Otsu mask)", f"{t['tissue_area_mm2']} mm2"),
        ("Extracted tissue patches", f"{pt['extracted_tissue_patches']:,} (stride {pt['stride']} px)"),
        ("Skipped background patches", f"{pt['skipped_background_patches']:,}"),
        ("Inference time", f"{inf['inference_seconds']} s ({inf['patches_per_second']} patches/s) on "
                           f"{inf['device']}, TTA = {inf['tta']}"),
        ("Total time", f"{stats['total_seconds']} s"),
        ("Positive patches (p >= threshold)", f"{p['positive_patches']:,} of {pt['extracted_tissue_patches']:,}"),
        ("**Tumour-positive tissue (patch-level estimate)**", f"**{p['tumor_positive_tissue_percent']} %**"),
    ]
    table = "| | |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)
    legend = ("Heatmap colour: light blue = low, dark navy = high probability; light grey = background "
              "(not analysed).")
    return f"{table}\n\n{legend}\n\n_{PATCH_LEVEL_NOTE}_"


def resolve_path(path: str | Path) -> Path:
    """A relative path is taken from the current directory if it exists there, else from the project root,
    so the app (and its example paths such as data/wsi/...) work when launched from any directory."""
    p = Path(path).expanduser()
    return p if p.is_absolute() or p.exists() else ROOT / p


def build_app(checkpoint: str, config_path: str = "config.yaml") -> gr.Blocks:
    checkpoint_path, config_path = resolve_path(checkpoint), resolve_path(config_path)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}. Train with train_kaggle.ipynb and extract "
                         f"wsi_cancer_outputs.zip into {ROOT} (see README).")
    wcfg_default = load_config(config_path)["wsi"]
    device = get_device()
    model, ckpt = load_checkpoint(checkpoint_path, device)
    normalizer = MacenkoNormalizer.from_config(ckpt["config"]["stain_norm"], ROOT)
    amp = ckpt["config"]["train"]["amp"]
    auc = ckpt["metrics"].get("roc_auc")
    model_info = (f"Checkpoint `{checkpoint}` (epoch {ckpt['epoch']}, validation ROC-AUC "
                  f"{auc:.4f}) on {describe_device(device)}." if auc is not None else
                  f"**Warning:** checkpoint `{checkpoint}` carries no validation metrics (e.g. an untrained "
                  f"test checkpoint) - its predictions are meaningless.")

    def analyse(upload, path_text, stride, threshold, tta, min_tissue, progress=gr.Progress()):
        typed = (path_text or "").strip().strip('"')
        if not (upload or typed):
            raise gr.Error("Upload a slide or enter the path of a slide on this machine.")
        slide_path = upload or str(resolve_path(typed))
        if not Path(slide_path).is_file():
            raise gr.Error(f"File not found: {upload or typed}")
        wcfg = dict(wcfg_default, stride=int(stride), threshold=float(threshold), tta=tta,
                    min_tissue_fraction=float(min_tissue))
        try:
            result = run_wsi_inference(slide_path, model, wcfg, device, normalizer, amp=amp,
                                       progress=lambda frac, msg: progress(frac, desc=msg))
        except (openslide.OpenSlideError, openslide.OpenSlideUnsupportedFormatError) as e:
            raise gr.Error(f"OpenSlide cannot read this file: {e}")
        except ValueError as e:  # e.g. missing MPP metadata
            raise gr.Error(str(e))
        images = result_images(result)
        return (images["thumbnail"], images["tissue_mask"], images["heatmap"], images["overlay"],
                stats_markdown(result["stats"]), result["stats"])

    examples = [[None, p.relative_to(ROOT).as_posix()] for p in sorted((ROOT / "data" / "wsi").glob("*"))
                if p.suffix.lower() in SLIDE_TYPES]

    with gr.Blocks(title="WSI Cancer Detection") as demo:
        gr.Markdown(f"# Whole-Slide Histopathology Cancer Detection\n{DISCLAIMER}\n\n{model_info}")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                upload = gr.File(label="Whole-slide image (OpenSlide format)", file_types=SLIDE_TYPES,
                                 type="filepath")
                path_text = gr.Textbox(label="...or path to a slide on this machine (faster for large files)",
                                       placeholder="data/wsi/CMU-1-Small-Region.svs")
                stride = gr.Dropdown([32, 48, 64, 96], value=int(wcfg_default["stride"]),
                                     label="Patch stride (px at ~0.97 um/px; 32 = centre regions tile the tissue)")
                threshold = gr.Slider(0.05, 0.95, value=float(wcfg_default["threshold"]), step=0.05,
                                      label="Tumour probability threshold")
                tta = gr.Radio(list(TTA_MODES), value=wcfg_default["tta"],
                               label="Test-time augmentation (flips = 4x, d4 = 8x compute)")
                min_tissue = gr.Slider(0.1, 1.0, value=float(wcfg_default["min_tissue_fraction"]), step=0.05,
                                       label="Minimum tissue fraction of a patch's 32x32 centre region")
                run = gr.Button("Run inference", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=[upload, path_text], label="Local slides in data/wsi")
            with gr.Column(scale=2):
                with gr.Row():
                    thumb = gr.Image(label="Slide thumbnail", type="numpy")
                    mask = gr.Image(label="Tissue mask (Otsu)", type="numpy")
                with gr.Row():
                    heat = gr.Image(label="Tumour-probability heatmap", type="numpy")
                    overlay = gr.Image(label="Heatmap overlay", type="numpy")
                stats_md = gr.Markdown()
                with gr.Accordion("All statistics (JSON)", open=False):
                    stats_json = gr.JSON()
        run.click(analyse, [upload, path_text, stride, threshold, tta, min_tissue],
                  [thumb, mask, heat, overlay, stats_md, stats_json])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    args = parser.parse_args()
    build_app(args.checkpoint, args.config).queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
