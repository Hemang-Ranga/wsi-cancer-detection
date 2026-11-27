"""Generate train_kaggle.ipynb from the project sources.

The notebook writes the *current* versions of the training modules into the Kaggle working directory
(%%writefile cells), so the checkpoint trained on Kaggle is produced by exactly the same code that the
local WSI pipeline uses to load it. Re-run this script after changing any embedded module:

    python scripts/build_kaggle_notebook.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
EMBEDDED = ["config.yaml", "utils.py", "data.py", "model.py", "stain_norm.py", "viz.py", "evaluate.py",
            "train.py", "gradcam.py"]
REFERENCE = "assets/macenko_reference.json"  # fitted Macenko parameters of the reference image

INTRO = """\
# Whole-Slide Histopathology Cancer Detection — ResNet-50 training on Kaggle (T4)

This notebook fine-tunes an ImageNet-pretrained **ResNet-50 (timm)** on the **Histopathologic Cancer Detection**
competition patches and exports a checkpoint for the local whole-slide inference pipeline (`wsi_infer.py`, `app.py`).

**Label semantics.** A patch is positive when its **central 32×32 px region contains at least one tumour pixel**;
tumour in the outer ring does not affect the label. The model is a patch classifier, not a segmentation model.

### Before running
1. **Add Input → Competitions → "Histopathologic Cancer Detection"** (accept the competition rules first).
2. **Settings → Accelerator → GPU T4** (one GPU is used; with "T4 ×2" the second GPU stays idle).
3. **Settings → Internet → On** — needed once to download the ImageNet weights of `resnet50.a1_in1k` from the Hugging Face Hub.
4. Run all cells interactively, or **Save Version → Save & Run All (Commit)** to train in the background.

### What it does
1. Checks the environment and locates the attached data.
2. Writes the project modules (identical to the local repository) into `/kaggle/working/wsi-cancer-detection`.
3. Checks the final configuration and runs a short sanity training run on a small stratified subset (fail fast).
4. Trains for 5 epochs at batch size 128 (AdamW, cosine schedule, float16 mixed precision, channels-last, Macenko stain normalisation with the repository's reference mosaic).
5. Evaluates the best checkpoint on the validation split without TTA, with flip TTA and with 8-view D4 TTA.
6. Generates Grad-CAM figures for random positive/negative validation patches and misclassified patches.
7. Packs `checkpoints/best.pt` and `results/` into **`/kaggle/working/wsi_cancer_outputs.zip`**.

### Afterwards (on your machine)
Download `wsi_cancer_outputs.zip` from the notebook's **Output** tab and extract it into the project root, which creates
`checkpoints/best.pt` and `results/…`. Then e.g.
`python wsi_infer.py --slide data/wsi/patient_099_node_4.tif --annotation data/wsi/patient_099_node_4.xml`
or `python app.py`.

The validation split is a stratified, seeded **patch-level** split of the labelled Kaggle data. The Kaggle data carries no
slide/patient ids, so patches from the same slide can fall into both splits — validation metrics are therefore optimistic
compared with a slide-level split. See the README for all limitations.
"""

CONFIG = """\
import os
# ---- run configuration (final) ------------------------------------------------------------
EPOCHS = 5
BATCH_SIZE = 128
AMP = True                  # float16 autocast + GradScaler (T4: fast FP16 tensor cores, no fast BF16)
STAIN_NORM = True           # Macenko, per-patch estimate, reference = assets/macenko_reference.json
NUM_WORKERS = min(8, os.cpu_count() or 4)   # Kaggle T4 sessions have 4 vCPUs; pinned memory is always on
SEED = 42
RUN_SANITY_CHECK = True     # 1 epoch on a small stratified subset before the full run (fail fast)
SANITY_SUBSET = 2048
TTA_MODES = ["flips", "d4"] # extra evaluations of the best checkpoint (in addition to no TTA)
INCLUDE_LAST_CHECKPOINT = False  # last.pt also holds optimizer state (~3x larger); only needed to resume
REQUIRE_GPU = True
EXTRA_OVERRIDES = []        # any further config overrides, e.g. ["train.lr=2e-4"]

KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
"""

ENV = """\
import importlib, os, platform, subprocess, sys
from pathlib import Path

if importlib.util.find_spec("timm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0"], check=True)

import torch, timm, torchvision, sklearn, pandas
print(f"Python {platform.python_version()} | torch {torch.__version__} | torchvision {torchvision.__version__} | "
      f"timm {timm.__version__} | scikit-learn {sklearn.__version__} | pandas {pandas.__version__}")
if torch.cuda.is_available():
    print("GPU:", ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())))
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])
elif REQUIRE_GPU:
    raise RuntimeError("No GPU found: Settings -> Accelerator -> GPU T4")
"""

FIND_DATA = """\
# The competition data is mounted under /kaggle/input (the exact sub-path depends on the Kaggle UI version).
input_root = Path(KAGGLE_INPUT)
hits = sorted({p.parent for pattern in ("train_labels.csv", "*/train_labels.csv", "*/*/train_labels.csv")
               for p in input_root.glob(pattern)})
if not hits:
    raise FileNotFoundError("train_labels.csv not found under /kaggle/input - "
                            "Add Input -> Competitions -> Histopathologic Cancer Detection")
DATA_ROOT = hits[0]
assert (DATA_ROOT / "train").is_dir(), f"{DATA_ROOT}/train missing"
labels = pandas.read_csv(DATA_ROOT / "train_labels.csv")
print(f"DATA_ROOT = {DATA_ROOT}")
print(f"{len(labels):,} labelled patches, {labels['label'].mean():.1%} positive (centre 32x32 contains tumour)")
"""

PROJECT_DIR = """\
PROJECT = Path(KAGGLE_WORKING) / "wsi-cancer-detection"
(PROJECT / "assets").mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
print("Working directory:", Path.cwd())
"""

RUNNER = """\
import base64, shlex

def run(*args):
    \"\"\"Run a project CLI, stream its output, and stop the notebook if it fails.\"\"\"
    cmd = [sys.executable, *map(str, args)]
    print("$", " ".join(shlex.quote(c) for c in cmd[1:]), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}")

# Macenko parameters fitted on the repository's reference image assets/macenko_reference.png
# (only used when STAIN_NORM = True; loading them is equivalent to fitting on the image)
Path("@@REFERENCE@@").write_bytes(base64.b64decode("@@REFERENCE_B64@@"))

COMMON = [f"seed={SEED}", f"data.root={DATA_ROOT.as_posix()}", f"data.num_workers={NUM_WORKERS}",
          f"train.batch_size={BATCH_SIZE}", f"train.amp={str(AMP).lower()}",
          f"stain_norm.enabled={str(STAIN_NORM).lower()}", "stain_norm.reference=@@REFERENCE@@", *EXTRA_OVERRIDES]

# ---- preflight: show and check the exact configuration train.py will use ----
sys.path.insert(0, str(PROJECT))
from utils import load_config
from stain_norm import MacenkoNormalizer
cfg = load_config("config.yaml", COMMON + [f"train.epochs={EPOCHS}"])
assert cfg["train"]["batch_size"] == BATCH_SIZE and cfg["train"]["epochs"] == EPOCHS
assert cfg["train"]["amp"] == AMP and cfg["stain_norm"]["enabled"] == STAIN_NORM
assert cfg["model"]["name"] == "resnet50.a1_in1k" and cfg["eval"]["threshold"] == 0.5
if STAIN_NORM:
    _norm = MacenkoNormalizer.from_config(cfg["stain_norm"], PROJECT)
    print("Macenko reference stain matrix (columns H, E):", _norm.stain_matrix_ref.round(3).tolist())
print(f"epochs={EPOCHS} batch={BATCH_SIZE} lr={cfg['train']['lr']} amp={AMP} stain_norm={STAIN_NORM} "
      f"workers={NUM_WORKERS} pin_memory=True | best checkpoint = max validation ROC-AUC")
"""

SANITY = """\
# Fail fast: one short epoch on a stratified subset (downloads the ImageNet weights, exercises AMP + checkpointing).
if RUN_SANITY_CHECK:
    run("train.py", "--set", *COMMON, f"data.subset={SANITY_SUBSET}", "train.epochs=1", "train.log_every=4",
        "train.checkpoint_dir=/tmp/sanity/checkpoints", "train.results_dir=/tmp/sanity/results")
"""

TRAIN = """\
run("train.py", "--set", *COMMON, f"train.epochs={EPOCHS}")
"""

EVALUATE = """\
for mode in TTA_MODES:
    run("evaluate.py", "--checkpoint", "checkpoints/best.pt", "--tta", mode)
"""

GRADCAM = """\
run("gradcam.py", "--checkpoint", "checkpoints/best.pt", "--source", "val", "--n", "4")
run("stain_norm.py", "demo", "--set", *COMMON)   # Macenko before/after on Kaggle patches (figure only)
"""

SHOW = """\
import json
from IPython.display import Image, Markdown, display

rows = []
for f in sorted(Path("results").glob("metrics_val*.json")):
    m = json.loads(f.read_text())
    rows.append({"evaluation": f.stem, "TTA": m.get("tta"), "ROC-AUC": m["roc_auc"], "accuracy": m["accuracy"],
                 "sensitivity": m["sensitivity"], "specificity": m["specificity"], "F1": m["f1"],
                 "confusion [[TN, FP], [FN, TP]]": m["confusion_matrix"]})
display(pandas.DataFrame(rows).round(4))
display(pandas.read_csv("results/history.csv").round(4))
for name in ["training_curves", "confusion_matrix", "roc_curve", "gradcam_val_samples", "gradcam_val_errors",
             "stain_normalization_examples"]:
    path = Path("results") / f"{name}.png"
    if path.exists():
        display(Markdown(f"**{name}**"), Image(filename=str(path)))
"""

PACKAGE = """\
import hashlib, zipfile, datetime

files = [Path("checkpoints/best.pt"), *sorted(p for p in Path("results").rglob("*") if p.is_file())]
if INCLUDE_LAST_CHECKPOINT:
    files.append(Path("checkpoints/last.pt"))
manifest = {
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "torch": torch.__version__, "timm": timm.__version__, "data_root": str(DATA_ROOT),
    "epochs": EPOCHS, "batch_size": BATCH_SIZE, "stain_norm": STAIN_NORM, "seed": SEED,
    "best_pt_sha256": hashlib.sha256(Path("checkpoints/best.pt").read_bytes()).hexdigest(),
}
Path("results/kaggle_run_manifest.json").write_text(json.dumps(manifest, indent=2))
files.append(Path("results/kaggle_run_manifest.json"))
out = Path(KAGGLE_WORKING) / "wsi_cancer_outputs.zip"
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in dict.fromkeys(files):
        zf.write(f, f.as_posix())
print(json.dumps(manifest, indent=2))
print(f"\\n{out} ({out.stat().st_size / 2**20:.1f} MiB) - download it from the Output tab and extract it "
      f"into the local project root.")
"""


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    ref_b64 = base64.b64encode((ROOT / REFERENCE).read_bytes()).decode()
    cells = [
        md(INTRO),
        md("## 1. Configuration"), code(CONFIG),
        md("## 2. Environment"), code(ENV),
        md("## 3. Locate the competition data"), code(FIND_DATA),
        md("## 4. Project code\nThe following cells are generated from the repository by "
           "`scripts/build_kaggle_notebook.py`; they are identical to the local modules."),
        code(PROJECT_DIR),
    ]
    for name in EMBEDDED:
        cells.append(code(f"%%writefile {name}\n" + (ROOT / name).read_text(encoding="utf-8")))
    cells += [
        code(RUNNER.replace("@@REFERENCE_B64@@", ref_b64).replace("@@REFERENCE@@", REFERENCE)),
        md("## 5. Sanity check"), code(SANITY),
        md("## 6. Training\nCheckpoints: `checkpoints/best.pt` (best validation ROC-AUC) and `checkpoints/last.pt`; "
           "per-epoch history in `results/history.csv`."), code(TRAIN),
        md("## 7. Evaluation with test-time augmentation\nThe dihedral TTA views (flips / 90° rotations) map the "
           "central 32×32 label region onto itself, so averaging their predictions keeps the label semantics."),
        code(EVALUATE),
        md("## 8. Grad-CAM and stain-normalisation figures"), code(GRADCAM),
        md("## 9. Results"), code(SHOW),
        md("## 10. Package outputs for the local pipeline"), code(PACKAGE),
    ]
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    }
    return nb


def main() -> None:
    nb = build()
    nbf.validate(nb)
    out = ROOT / "train_kaggle.ipynb"
    nbf.write(nb, out)
    print(f"Wrote {out} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
