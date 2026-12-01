"""Check rendered numerical tables and pixels against the paper's reference digests."""

import hashlib
import json
from pathlib import Path
import re
from PIL import Image

ROOT = Path(__file__).resolve().parent


def table_bodies(text):
    bodies = re.findall(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", text, re.S)
    return [re.sub(r"\s+", "", body) for body in bodies]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def figure_digest(path):
    with Image.open(path) as figure:
        image = figure.convert("RGB")
        return digest(f"{image.width}x{image.height}:".encode() + image.tobytes())


def main():
    references = json.loads((ROOT / "display-digests.json").read_text())
    for label, expected in references.items():
        path = ROOT / "output" / label
        if label.startswith("figure"):
            actual = figure_digest(path.with_suffix(".png"))
        else:
            (body,) = table_bodies(path.with_suffix(".tex").read_text())
            actual = digest(body.encode())
        if actual != expected:
            raise ValueError(f"{label}: rendered content differs from the publication")
    print(f"{len(references)} tables and figures match.")


if __name__ == "__main__":
    main()
