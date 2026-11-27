"""train_kaggle.ipynb must embed exactly the current project modules (regenerate with
`python scripts/build_kaggle_notebook.py`), so the Kaggle checkpoint matches the local loader."""
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_embedded_modules_match_repository():
    nb = nbformat.read(ROOT / "train_kaggle.ipynb", as_version=4)
    embedded = {}
    for cell in nb.cells:
        if cell.cell_type == "code" and cell.source.startswith("%%writefile "):
            header, _, body = cell.source.partition("\n")
            embedded[header.split(maxsplit=1)[1]] = body
    assert {"train.py", "model.py", "data.py", "utils.py", "config.yaml"} <= set(embedded)
    for name, body in embedded.items():
        assert body == (ROOT / name).read_text(encoding="utf-8"), f"{name} is out of date in the notebook"


def test_embedded_stain_reference_matches_repository():
    nb = nbformat.read(ROOT / "train_kaggle.ipynb", as_version=4)
    source = next(c.source for c in nb.cells if "macenko_reference.json" in c.source and "b64decode" in c.source)
    import base64
    import re

    payload = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', source).group(1)
    shipped = json.loads(base64.b64decode(payload))
    current = json.loads((ROOT / "assets" / "macenko_reference.json").read_text())
    assert shipped == current
