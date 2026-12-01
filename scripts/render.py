"""Render one publication display, using the catalog's publication order."""

from pathlib import Path
import sys
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import export


def render(label):
    name = json.loads((ROOT / "catalog.json").read_text())[label]
    export.OUT.mkdir(exist_ok=True)
    export.render_display(label, name)
    if label.startswith("figure"):
        path = export.OUT / (name + ".pdf")
        subprocess.run(
            [
                "pdftocairo",
                "-singlefile",
                "-png",
                "-r",
                "720",
                str(path),
                str(export.OUT / label),
            ],
            check=True,
        )
    else:
        (export.OUT / (name + ".tex")).replace(export.OUT / (label + ".tex"))
