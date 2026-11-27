"""Download the sample whole-slide images used in this project into data/wsi/ and verify checksums.

    python scripts/download_wsi_samples.py            # all samples (~1.7 GB)
    python scripts/download_wsi_samples.py --small    # only the 1.9 MB Aperio test slide

Sources
  * OpenSlide test data (Aperio .svs, Carnegie Mellon University): https://openslide.cs.cmu.edu/download/openslide-testdata/
    Used only to test .svs handling; not lymph-node tissue.
  * CAMELYON17 (sentinel lymph nodes, breast-cancer metastases; CC0 1.0), AWS Open Data bucket
    s3://camelyon-dataset: one slide with a macro-metastasis + its reference annotation, and one
    slide labelled negative from the same patient. MD5s from CAMELYON17/checksums.md5.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENSLIDE = "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio"
CAMELYON17 = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON17"
SAMPLES = [  # (file name, url, md5 or None, small)
    ("CMU-1-Small-Region.svs", f"{OPENSLIDE}/CMU-1-Small-Region.svs", None, True),
    ("CMU-1.svs", f"{OPENSLIDE}/CMU-1.svs", None, False),
    ("patient_099_node_4.tif", f"{CAMELYON17}/images/patient_099_node_4.tif", "51a28a09a0cc9d47e1ea5b6c2b165294", False),
    ("patient_099_node_4.xml", f"{CAMELYON17}/annotations/patient_099_node_4.xml", None, False),
    ("patient_099_node_3.tif", f"{CAMELYON17}/images/patient_099_node_3.tif", "9a8c064908c3412a7497097880f348bd", False),
]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--small", action="store_true", help="only the small Aperio test slide")
    parser.add_argument("--out", default=str(ROOT / "data" / "wsi"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, url, checksum, small in SAMPLES:
        if args.small and not small:
            continue
        dest = out / name
        if not dest.exists():
            print(f"Downloading {url}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            tmp.rename(dest)
        if checksum:
            ok = md5(dest) == checksum
            print(f"{name}: MD5 {'OK' if ok else 'MISMATCH'}")
            if not ok:
                raise SystemExit(f"Checksum mismatch for {dest}; delete it and retry.")
        else:
            print(f"{name}: present ({dest.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
