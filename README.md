# Whole-Slide Histopathology Cancer Detection Pipeline

An end-to-end PyTorch pipeline that fine-tunes an ImageNet-pretrained **ResNet-50** on the Kaggle
*Histopathologic Cancer Detection* patches (on a Kaggle **T4** GPU, mixed precision) and applies it to
**gigapixel whole-slide images** with OpenSlide: resolution matching, Otsu tissue segmentation, batched GPU
patch inference, centre-region-aware heatmaps, Grad-CAM explanations and a Gradio demo.

> **Research and education project — not a medical device.** Nothing here has been validated for diagnosis.
> All tumour estimates are **patch-level classifications**, not pixel-accurate tumour segmentation.

## Project status — what has and has not been run

| Component | Status |
|---|---|
| Patch training on the Kaggle data (`train_kaggle.ipynb`, T4) | **Run once on Kaggle (Tesla T4, 5 epochs, batch 128, float16 AMP, Macenko on, seed 42; ~42 min of training).** Best checkpoint = epoch 5, validation ROC-AUC **0.9890** (0.9914 with D4 TTA) on the 44,005-patch held-out split. Single run, no repeats or ablations; see [results](#results) and [limitations](#limitations). `checkpoints/best.pt` SHA-256 matches the run manifest. |
| WSI pipeline (`wsi_infer.py`) | Run with the trained checkpoint on 4 slides (2 Aperio `.svs`, 2 CAMELYON17 lymph-node `.tif`) on the local RTX 2050. On `patient_099_node_4`, predicted tumour-positive tissue is 14.7 %, compared with 15.6 % annotated (cell-level ROC-AUC 0.983 against the CAMELYON17 annotation). This is a check on **one slide**, not a validation. The negative node_3 shows 2.2 % false-positive foci (see [limitations](#limitations)). Geometry and coordinate mapping are verified independently of the model (see [verified without a trained model](#verified-without-a-trained-model)). |
| Grad-CAM (`gradcam.py`) | Run with the trained checkpoint on validation patches (Kaggle notebook) and on WSI patches (`scripts/run_wsi_examples.py`). |
| Gradio app (`app.py`) | Loads `checkpoints/best.pt` together with the Macenko settings stored in it. A 902 MB upload of `patient_099_node_4.tif` through the app gave results identical to `wsi_infer.py` (63,202 patches, 14.69 % tumour-positive, ~57 s on the RTX 2050). Missing paths, folders, non-slide files and corrupt or plain TIFFs are rejected with an error message. |
| Macenko stain normalisation (`stain_norm.py`) | **Enabled for the final training run** (per-patch estimate, shipped reference mosaic) and mirrored in WSI inference. Unit-tested, including blank/low-tissue/invalid patches; used in the Kaggle training run. Its effect versus no normalisation has not been measured (no ablation). |

## Contents
- [Label semantics](#label-semantics)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Methodology](#methodology)
- [Installation](#installation)
- [Reproducing the experiment](#reproducing-the-experiment)
- [Results](#results)
- [Verified without a trained model](#verified-without-a-trained-model)
- [Limitations](#limitations)
- [Not verified / not executed](#not-verified--not-executed)
- [Data, licences and references](#data-licences-and-references)

## Label semantics

The Kaggle (PCam-derived) label of a 96×96 patch is **positive if the central 32×32 px region contains at
least one pixel of tumour tissue**; tumour in the outer ring does not change the label. The project keeps
this meaning everywhere:

- **Augmentation and TTA** use only the dihedral group D4 (90° rotations and flips), which maps the central
  32×32 region exactly onto itself. Random crops, translations and rescaling are deliberately not used.
  Unit tests check that no transform moves content into or out of the label region.
- **WSI heatmaps** assign each patch's probability to the slide area covered by its **central 32×32
  region**, not to the whole 96×96 patch. With the default stride of 32 px the centre regions tile the
  tissue exactly.
- **Tissue filtering** keeps a patch only if its *centre region* is mostly tissue.
- The reported **tumour-positive tissue percentage** is the share of analysed centre regions whose patch was
  classified positive. It is a patch-level estimate, **not a segmentation**.

## Architecture

```mermaid
flowchart LR
  subgraph K["Kaggle notebook (NVIDIA T4)"]
    A["train/*.tif + train_labels.csv<br/>(Add Input)"] --> B["stratified 80/20 split<br/>seed 42"]
    B --> C["Macenko (per patch)<br/>D4 + colour jitter"]
    C --> D["ResNet-50 (timm, ImageNet)<br/>1-logit head, AMP fp16"]
    D --> E["best.pt + metrics, ROC,<br/>confusion matrix, Grad-CAM"]
  end
  E -- "wsi_cancer_outputs.zip" --> M
  subgraph L["Local machine"]
    S["WSI (.svs / .tif / ...)"] --> I["inspect levels,<br/>downsamples, MPP"]
    I --> P["read plan<br/>~0.972 µm/px"]
    I --> T["thumbnail + Otsu<br/>tissue mask"]
    P --> G["96×96 grid, stride 32<br/>centre 32×32 must be tissue"]
    T --> G
    G --> M["tile reads + batched<br/>GPU inference (AMP, TTA)"]
    M --> H["centre-region heatmap,<br/>overlay, statistics"]
    M --> X["Grad-CAM"]
    H --> U["Gradio app"]
  end
```

## Project structure

```
config.yaml              all settings (CLI override: --set section.key=value)
data.py                  labels, stratified split, label-preserving augmentation, Dataset
model.py                 timm ResNet-50 with 1-logit head, D4 test-time augmentation, checkpoint I/O
train.py                 training loop (AdamW, warm-up + cosine, AMP, channels-last, resume)
evaluate.py              ROC-AUC / accuracy / sensitivity / specificity / confusion matrix, TTA evaluation
wsi_infer.py             OpenSlide WSI pipeline: inspection, read plan, tissue mask, patch grid, heatmap
gradcam.py               Grad-CAM (validation patches, WSI patches or image files)
app.py                   Gradio demo
stain_norm.py            Macenko normalisation, reference construction, demo figure
viz.py                   all figures (one consistent style)
utils.py                 config, seeding, device helpers
train_kaggle.ipynb       Kaggle training notebook (generated by scripts/build_kaggle_notebook.py)
assets/                  Macenko reference image + fitted parameters
scripts/                 notebook builder, sample-slide downloader, WSI example runner, README results updater
tests/                   unit, pipeline and end-to-end smoke tests (pytest)
results/                 all generated figures and statistics
```

## Methodology

### Data and split
The labelled Kaggle training set (220,025 RGB patches of 96×96 px from lymph-node sections, ~40.5 % positive)
is split **80/20 with stratification by label** using
`sklearn.model_selection.train_test_split(random_state=42)`. A SHA-1 fingerprint of the validation ids is
stored in every checkpoint, and `evaluate.py` refuses to evaluate if the rebuilt split differs. The Kaggle
test set has no public labels and is not used.

### Model and training
- `timm` **ResNet-50** (`resnet50.a1_in1k`, ImageNet-1k pretrained) with a single-logit head, dropout 0.2,
  `BCEWithLogitsLoss`.
- AdamW (lr 3e-4, weight decay 0.01), batch size 128, 5 epochs, linear warm-up for 0.3 epochs followed by
  per-step cosine decay.
- **Mixed precision** via `torch.autocast(float16)` and `GradScaler`. The T4 has fast FP16 tensor cores but no
  fast BF16. The model uses channels-last memory format.
- `checkpoints/last.pt` (with optimizer, scheduler and scaler state, for `--resume`) and `checkpoints/best.pt`
  (best validation ROC-AUC) are written every epoch. `results/history.csv` is written every epoch.
- Seeds are set for Python, NumPy and PyTorch, and the DataLoader shuffling uses a seeded generator.
  `cudnn.benchmark` is on for speed, so GPU runs are reproducible in configuration but not bit-exact.

### Augmentation (label-preserving)
Random D4 element (rotation by k·90° plus optional mirror) and colour jitter (brightness/contrast/saturation 0.2,
hue 0.05) for stain robustness. ImageNet mean/std normalisation is taken from the timm pretrained config.

### Macenko stain normalisation (enabled in the final run)
`stain_norm.enabled: true` normalises patches to the reference in training **and** inference. The checkpoint
records the setting and the reference, so inference always mirrors training. The notebook ships the reference's
fitted parameters (`assets/macenko_reference.json`), which are identical to fitting on
`assets/macenko_reference.png` (tested).

- **Reference image.** An 8×8 mosaic of 64 sharp, tissue-rich patches from the CC0 CAMELYON17 slide
  `patient_099_node_3`, extracted at the training resolution. A mosaic is used so the H and E vectors are
  estimated over nuclei, stroma and vessels together. A single lymphocyte-dense 96×96 patch was tried first,
  and its "eosin" vector came out purple.
- **Source stain estimate.** Per patch, in training (the Kaggle data has no slide ids) and, by default, in WSI
  inference too (`wsi.stain_estimation: patch`), so the model sees identically processed patches.
  `wsi.stain_estimation: slide` (one estimate per slide from 64 tissue patches) is available but was not
  used in training.
- **Safe fallback.** Blank, low-tissue (< 500 stained pixels), single-stain or otherwise degenerate patches,
  non-finite results and non-RGB/uint8 inputs are passed through unchanged, never raised. On 1,000 real tissue
  patches from two slides 6.7 % took this path.

![Macenko normalisation of WSI patches](results/stain_normalization_wsi_examples.png)
*Left four: CMU-1.svs (Aperio, different lab/scanner); right four: CAMELYON17 `patient_099_node_4`.*

### Evaluation and test-time augmentation
Validation metrics at a fixed threshold of 0.5 (not tuned on validation data): ROC-AUC, accuracy,
sensitivity (recall of label 1), specificity, precision, F1 and the confusion matrix. TTA averages the
probabilities of 4 (`flips`) or 8 (`d4`) dihedral views. These views keep the label region in place, so TTA is
consistent with the label semantics.

### Whole-slide inference
1. **Slide inspection.** Level-0 size, pyramid levels, downsample factors, vendor and MPP. MPP is taken from
   `openslide.mpp-x/y`, then the TIFF resolution tags, then `--mpp`, then objective power (10/power), in that
   order. The source is recorded in the statistics.
2. **Resolution matching.** The Kaggle/PCam patches come from CAMELYON16 scans at 0.243 µm/px (40×),
   downsampled 4× to a 10× equivalent ([PCam README](https://github.com/basveeling/pcam)), so the
   target is **0.972 µm/px**. The pipeline reads the coarsest pyramid level that is not coarser than the
   target. If that level is within ±5 % of the target it is read natively; otherwise regions are resized to
   exactly 0.972 µm/px.

   | Slide | Level-0 MPP | Levels (downsamples) | Read plan | Patch resolution |
   |---|---|---|---|---|
   | CMU-1.svs (Aperio, 20×) | 0.499 | 3 (1, 4, 16) | level 0, resampled ×1.95 | 0.972 µm/px |
   | patient_099_node_4.tif (CAMELYON17, Philips) | 0.25 | 9 (1 … 256) | level 2, native | 1.000 µm/px (+2.9 %) |

3. **Tissue segmentation.** The thumbnail is read at about 8 µm/px. Tissue is pixels whose HSV saturation is
   above the Otsu threshold (glass is unsaturated), excluding near-black pixels. A morphological close/open
   follows, and fragments smaller than 0.05 mm² are removed.
4. **Patch grid.** 96×96 patches with a configurable stride (default 32, a multiple of 8). A patch is
   extracted only if at least 50 % of its **central 32×32 region** is tissue, measured with an integral image
   of the mask. The rest of the grid positions are counted as skipped background.
5. **Extraction and batched inference.** Patches are read tile by tile, one OpenSlide call per up to 16×16
   patch positions, with read-ahead threads. They are normalised on the GPU and classified in batches of 512
   under float16 autocast, with optional TTA.
6. **Mapping back.** Patch (r, c) has its top-left at grid pixel (32c, 32r) (stride 32) and its label region at
   (32c + 32, 32r + 32), i.e. heatmap cell (r + 1, c + 1). For other strides the heatmap cell is
   gcd(stride, 32), and overlapping centre regions are averaged (stride < 32) or leave gaps (stride > 32).
   `patch_predictions.csv` lists level-0 coordinates of each patch and of its label region.
7. **Outputs** in `results/wsi/<slide>/`: `thumbnail.png`, `tissue_mask.png`, `heatmap.png`, `overlay.png`,
   `summary.png`, `stats.json` (all statistics), `patch_predictions.csv` and `heatmap_cells.npy`. Optionally
   CAMELYON annotation contours are drawn, with a single-slide comparison. Reported statistics: extracted
   patches, skipped background patches, inference time and throughput, positive patches, and **tumour-positive
   tissue percentage (patch-level estimate)**.

### Grad-CAM
Gradients of the explained logit (the predicted class by default) with respect to `layer4` and `layer3`
activations, channel weights from global-average-pooled gradients, ReLU, bilinear upsampling. With 96×96
inputs these feature maps are only **3×3 and 6×6**, so the maps are coarse. The figures sample positive and
negative validation patches randomly (seeded, not cherry-picked) and show misclassified patches separately.

## Installation

Python 3.10+; tested on Windows 11 with Python 3.12.5, PyTorch 2.14.1 + CUDA 12.6, timm 1.0.31,
openslide-python 1.4.7 with OpenSlide 4.0.1 (`openslide-bin`), Gradio 6.31.0.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt   # openslide-bin ships the OpenSlide binaries - no separate install
```

## Reproducing the experiment

**1. Train on Kaggle (T4).** Upload `train_kaggle.ipynb` to Kaggle (*Create → Import Notebook*), then:
- *Add Input → Competitions →* **Histopathologic Cancer Detection** (accept the competition rules first)
- *Settings → Accelerator →* **GPU T4**, *Internet →* **On** (for the ImageNet weights)
- *Save Version → Save & Run All*

The notebook writes the project modules (identical to this repository; regenerate with
`python scripts/build_kaggle_notebook.py` after changing code). It then runs a 1-epoch sanity check on 2,048
patches, the full training, TTA evaluation and Grad-CAM, and packs `wsi_cancer_outputs.zip`.

**2. Bring the outputs home.** Download `wsi_cancer_outputs.zip` from the notebook's *Output* tab and extract
it into the project root. This creates `checkpoints/best.pt` and `results/…`. To skip retraining, download the
checkpoint directly from the
[v1.0 release](https://github.com/Hemang-Ranga/wsi-cancer-detection/releases/tag/v1.0) and place it at
`checkpoints/best.pt`.

**3. Sample slides.**
```bash
python scripts/download_wsi_samples.py           # ~1.7 GB, MD5-checked; --small for the 1.9 MB test slide only
```

**4. Whole-slide inference.**
```bash
python wsi_infer.py --slide data/wsi/patient_099_node_4.tif --annotation data/wsi/patient_099_node_4.xml
python wsi_infer.py --slide data/wsi/CMU-1.svs --tta d4 --set wsi.stride=64
python wsi_infer.py --slide data/wsi/CMU-1.svs --inspect-only      # no model: inspection + tissue + grid
python scripts/run_wsi_examples.py                                 # all sample slides + WSI Grad-CAM
```

**5. Grad-CAM.**
```bash
python gradcam.py --source wsi --slide data/wsi/patient_099_node_4.tif \
    --predictions results/wsi/patient_099_node_4/patch_predictions.csv
```

**6. Demo app.** `python app.py` → http://127.0.0.1:7860. It loads `checkpoints/best.pt` by default
(`--checkpoint` to change). Upload a slide, type a local path (faster for multi-GB files), or click one of the
example slides from `data/wsi/`. You can set stride, threshold, TTA and tissue fraction. The app shows the
slide thumbnail, tissue mask, probability heatmap, overlay and a statistics table. A CAMELYON17 slide takes
about 1 minute on a 4 GB laptop GPU (TTA `d4` takes about 8× as long). `--share` creates a temporary public link.

**7. Refresh the README results** from the files in `results/`: `python scripts/update_readme_results.py`.

**8. Tests.** `pytest -m "not slow"` (fast) and `pytest -m slow` (CPU-only end-to-end runs of the CLIs and of
the notebook on synthetic data).

To train locally instead (e.g. on another GPU): `python train.py --set data.root=<dir with train/ and train_labels.csv>`,
then `python evaluate.py --tta d4`.

## Results

The section below is generated by `scripts/update_readme_results.py` from the files in `results/`. It is
never edited by hand.

<!-- RESULTS:START -->

### Patch classification (Kaggle validation split)

Run: Tesla T4, torch 2.11.0+cu130, timm 1.0.30, 5 epochs, batch size 128, stain normalisation on, seed 42 (2026-11-07T23:10:38+00:00).

Checkpoint `checkpoints/best.pt` (epoch 5), 44,005 validation patches (17,823 positive), threshold 0.5 (fixed, not tuned).

| Evaluation | ROC-AUC | Accuracy | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|---|
| no TTA | 0.9890 | 0.9544 | 0.9336 | 0.9686 | 0.9529 | 0.9431 |
| flip TTA (4 views) | 0.9911 | 0.9611 | 0.9409 | 0.9749 | 0.9622 | 0.9514 |
| D4 TTA (8 views) | 0.9914 | 0.9617 | 0.9411 | 0.9757 | 0.9634 | 0.9521 |

Confusion matrix (no TTA): TN 25,359 · FP 823 · FN 1,184 · TP 16,639.

| Epoch | Train loss | Val loss | Val ROC-AUC | Val accuracy | Epoch time (s) |
|---|---|---|---|---|---|
| 1 | 0.3168 | 0.1879 | 0.9759 | 0.9297 | 792 |
| 2 | 0.1854 | 0.1617 | 0.9825 | 0.9388 | 430 |
| 3 | 0.1537 | 0.1366 | 0.9868 | 0.9495 | 423 |
| 4 | 0.1352 | 0.1269 | 0.9886 | 0.9535 | 424 |
| 5 | 0.1275 | 0.1247 | 0.9890 | 0.9544 | 427 |

![Training curves](results/training_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![ROC curve](results/roc_curve.png)

### Grad-CAM

Grad-CAM on random positive and negative validation patches:

![random positive and negative validation patches](results/gradcam_val_samples.png)

Grad-CAM on misclassified validation patches (false negatives, then false positives):

![misclassified validation patches (false negatives, then false positives)](results/gradcam_val_errors.png)

### Whole-slide inference

| Slide | Patch MPP | Tissue patches | Skipped background | Inference | Tumour-positive tissue* |
|---|---|---|---|---|---|
| patient_099_node_4.tif | 1.0 | 63,202 | 551,066 | 56.7 s (1114.6 patches/s, NVIDIA GeForce RTX 2050 (4.0 GiB), TTA none) | 14.69 % |
| patient_099_node_3.tif | 1.0 | 88,107 | 629,337 | 84.82 s (1038.7 patches/s, NVIDIA GeForce RTX 2050 (4.0 GiB), TTA none) | 2.24 % |
| CMU-1.svs † | 0.972 | 72,310 | 314,300 | 78.33 s (923.2 patches/s, NVIDIA GeForce RTX 2050 (4.0 GiB), TTA none) | 75.21 % |
| CMU-1-Small-Region.svs † | 0.972 | 551 | 934 | 1.15 s (477.6 patches/s, NVIDIA GeForce RTX 2050 (4.0 GiB), TTA none) | 43.19 % |

\* Patch-level estimate: share of analysed tissue (32×32-px centre regions, ~31 µm) whose patch was classified tumour-positive at threshold 0.5. Not a pixel-accurate segmentation.

† Not lymph node tissue (OpenSlide test slide). Included only to exercise the pipeline on Aperio `.svs` files. Predictions are out-of-domain and meaningless.

Single-slide comparison with the CAMELYON17 reference annotation (cell level; a sanity check of the pipeline, **not** a validation of detection performance):

| Slide | Annotated tumour (% of analysed tissue) | Predicted tumour-positive (%) | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| patient_099_node_4.tif | 15.61 | 14.69 | 0.9831 | 0.8856 | 0.9897 |

**patient_099_node_4.tif**

![patient_099_node_4.tif summary](results/wsi/patient_099_node_4/summary.png)

![Grad-CAM on patient_099_node_4.tif patches](results/wsi/patient_099_node_4/gradcam_wsi_patches.png)

**patient_099_node_3.tif**

![patient_099_node_3.tif summary](results/wsi/patient_099_node_3/summary.png)

![Grad-CAM on patient_099_node_3.tif patches](results/wsi/patient_099_node_3/gradcam_wsi_patches.png)

**CMU-1.svs**

![CMU-1.svs summary](results/wsi/CMU-1/summary.png)

![Grad-CAM on CMU-1.svs patches](results/wsi/CMU-1/gradcam_wsi_patches.png)

**CMU-1-Small-Region.svs**

![CMU-1-Small-Region.svs summary](results/wsi/CMU-1-Small-Region/summary.png)

![Grad-CAM on CMU-1-Small-Region.svs patches](results/wsi/CMU-1-Small-Region/gradcam_wsi_patches.png)

<!-- RESULTS:END -->

## Verified without a trained model

These results do not depend on model weights and were produced on the development machine (Windows 11,
NVIDIA GeForce RTX 2050 Laptop GPU with 4 GB, inference only).

**Slide inspection, tissue segmentation and patch extraction** (`wsi_infer.py --inspect-only`, stride 32):

| Slide | Tissue type | Level-0 size | Tissue area | Tissue patches | Skipped background |
|---|---|---|---|---|---|
| patient_099_node_4.tif | lymph node, macro-metastasis (CAMELYON17) | 116,224 × 87,040 | 64.0 mm² | 63,202 | 551,066 |
| patient_099_node_3.tif | lymph node, labelled negative (CAMELYON17) | 131,072 × 90,112 | 89.9 mm² | 88,107 | 629,337 |
| CMU-1.svs | not lymph node (OpenSlide test slide) | 46,000 × 32,914 | 69.8 mm² | 72,310 | 314,300 |
| CMU-1-Small-Region.svs | not lymph node (OpenSlide test slide) | 2,220 × 2,967 | 0.56 mm² | 551 | 934 |

![Tissue segmentation, patient_099_node_4](results/tissue_segmentation/patient_099_node_4/summary.png)
![Tissue segmentation, CMU-1](results/tissue_segmentation/CMU-1/summary.png)

**Coordinate mapping.** `tests/test_wsi_pipeline.py` replaces the CNN with a "centre probe" whose output
equals the mean intensity of the patch's central 32×32 region, then compares every heatmap cell with an
independent direct OpenSlide read of that slide region. On CMU-1-Small-Region (all 551 patches), the median
absolute error is **0.0007** (max 0.0083, intensities in [0, 1]). Reading the neighbouring cell instead gives
0.0365. On `patient_099_node_4`, the CAMELYON17 tumour annotation projects onto the expected nodal region,
and 98.4 % of annotated tumour cells (9,865 of 10,028) lie inside the analysed tissue.

**WSI inference throughput** (batch 512, float16, no TTA, stride 32; timed with randomly initialised weights,
since speed does not depend on weight values; reading and classification are included):

| Slide | Read plan | Patches | In-process, no read-ahead | **2 read-ahead threads (default)** | 2 / 4 worker processes |
|---|---|---|---|---|---|
| patient_099_node_4.tif | level 2, native | 63,202 | 1,484 patches/s (42.6 s) | **2,435 patches/s (26.0 s)** | 1,359 / 971 patches/s |
| CMU-1.svs | level 0, resampled | 72,310 | 1,205 patches/s (60.0 s) | **2,355 patches/s (30.7 s)** | 1,246 / 875 patches/s |

These timings were taken **without** stain normalisation. With the final configuration (Macenko per-patch
estimate, as stored in the checkpoint), the trained model ran at 1,115 patches/s on patient_099_node_4
(56.7 s), 1,039 patches/s on patient_099_node_3 (84.8 s) and 923 patches/s on CMU-1 (78.3 s), on the same
machine with 2 read-ahead threads. Per-patch Macenko runs on the CPU, so it roughly halves throughput.

On Windows, DataLoader worker processes are slower than threads because of process start-up and IPC.
OpenSlide and OpenCV release the GIL, so read-ahead threads overlap slide reading with GPU work. Worker
processes (`wsi.num_workers`) were not benchmarked on Linux.

**Tests.** `pytest`: 29 fast tests and 2 slow CPU-only end-to-end tests, all passing on the development
machine.
- **Fast tests** cover geometry, D4 label-region invariance, the Otsu mask, Macenko on synthetic H&E with
  known stain vectors, Macenko edge cases (blank, low-tissue, single-stain, invalid input), reference JSON/PNG equivalence, inspect-only mode, centre-probe mapping, statistics
  consistency, the README results generator, and that the notebook embeds the current sources.
- **Slow tests** run train → resume → TTA evaluation → Grad-CAM → WSI inference with the produced checkpoint,
  and a full execution of `train_kaggle.ipynb` against a synthetic Kaggle-style input, checking that its
  exported checkpoint loads locally.

## Limitations

- **Optimistic validation metrics.** The Kaggle data has no slide or patient ids, so the random patch-level
  split lets patches of the same slide appear in both training and validation. Metrics will overestimate
  performance on unseen slides; a slide-level split (e.g. the original PCam splits) would be stricter.
  `best.pt` is chosen by validation ROC-AUC, which adds mild selection bias.
- **Patch-level, not pixel-level.** The model answers "is there tumour in the central 32×32 region
  (~31 µm)?". Heatmaps have ~31 µm resolution, and the tumour-positive percentage depends on threshold,
  stride and tissue filter. It is not a segmentation or an area measurement.
- **Domain shift.** Training data comes from two CAMELYON16 centres. The demo slides come from another centre
  and scanner (CAMELYON17 centre 4, Philips) or are not lymph node at all (CMU-1). Performance on them is
  unvalidated, and predictions on CMU-1 are out-of-domain and meaningless (75 % "tumour-positive" there
  is an artefact, not a finding).
- **False positives on a negative node.** On `patient_099_node_3` (CAMELYON17 label: negative) 2.2 % of
  analysed tissue is classified tumour-positive (1.0 % at p ≥ 0.9). The positives form small round foci
  inside lymphoid tissue. The highest-probability patches show clusters of larger, paler nuclei, which looks
  like germinal-centre tissue, a known failure mode of PCam-trained models. This interpretation has not
  been checked by a pathologist. Any slide-level decision would need a rule beyond "any positive patch".
- **Resolution.** Native level reads are accepted within ±5 % of 0.972 µm/px (CAMELYON17: 1.0 µm/px). MPP
  metadata is trusted; without it, the objective-power fallback is a rough approximation.
- **Tissue detection.** Otsu on saturation misses very pale fat and loose connective tissue (visible on the
  CAMELYON17 slides), can include saturated pen ink, and drops fragments below 0.05 mm². A border strip of up
  to ~64 px (patch resolution) is not analysed, because every patch must lie fully inside the slide.
- **Grad-CAM** maps are 3×3 (`layer4`) or 6×6 (`layer3`) upsampled to 96×96. They show coarse evidence
  regions, not tumour boundaries.
- **Macenko** per-patch estimation is unreliable on single-stain patches; those fall back to the
  unnormalised patch (consistently in training and inference). The reference comes from one CAMELYON17 slide.
- **Annotation comparison** (`--annotation`) covers one slide against coarse polygon annotations. It checks
  the pipeline; it is not a detection-performance validation (CAMELYON uses lesion-level FROC and slide-level
  AUC on many slides).
- Calibration and the 0.5 threshold have not been studied.

## Not verified / not executed

- **Training was run once** (one seed, one configuration), so run-to-run variance is unknown. No held-out
  test set (e.g. the PCam test split) was evaluated; all patch metrics come from the patch-level validation
  split (see [limitations](#limitations)).
- Whether Macenko normalisation improves results over colour augmentation alone has not been compared
  (no ablation; one final configuration).
- WSI predictions were checked against a reference annotation on **one** slide only (`patient_099_node_4`).
  Slide-level detection performance (many slides, FROC / slide AUC) has not been measured. The node_3
  false-positive hot spots were not reviewed by a pathologist.
- The Gradio app was tested through its HTTP API (`gradio_client`), including a 902 MB slide upload, and the
  page was rendered in headless Chrome. Results were not clicked through by hand in a browser, and uploads of
  slides larger than 1 GB were not tried. Large local files are best opened with the path field, which
  avoids copying the file.

## Data, licences and references

- **Kaggle Histopathologic Cancer Detection** — competition data derived from PatchCamelyon. Used under the
  competition rules and not redistributed here.
- **PatchCamelyon (PCam)** — B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling, *Rotation Equivariant
  CNNs for Digital Pathology*, MICCAI 2018; dataset details: https://github.com/basveeling/pcam
- **CAMELYON16** — B. Ehteshami Bejnordi et al., *Diagnostic Assessment of Deep Learning Algorithms for
  Detection of Lymph Node Metastases in Women With Breast Cancer*, JAMA 2017.
- **CAMELYON17** — P. Bándi et al., *From Detection of Individual Metastases to Classification of Lymph Node
  Status at the Patient Level: The CAMELYON17 Challenge*, IEEE TMI 2019. Data licensed **CC0 1.0**, from
  the AWS Open Data bucket `s3://camelyon-dataset`. The slides `patient_099_node_3/4` and their annotation are
  used for the demo and the stain reference.
- **OpenSlide test data** — `CMU-1.svs`, `CMU-1-Small-Region.svs` (CC0), https://openslide.cs.cmu.edu/download/openslide-testdata/
- M. Macenko et al., *A method for normalizing histology slides for quantitative analysis*, ISBI 2009.
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- A. C. Ruifrok, D. A. Johnston, *Quantification of histochemical staining by color deconvolution*, Anal. Quant. Cytol. Histol. 2001.
