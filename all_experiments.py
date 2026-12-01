"""Enumerate or serially execute the full scored experiment design."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cases():
    with (ROOT / "data/workloads.csv").open() as source:
        for row in csv.DictReader(source):
            yield [
                "benchmark",
                *[row[k] for k in ("family", "method", "level", "n", "seed")],
            ]
    for method in ("deeponet", "modal", "feature", "fd", "fem", "spectral", "original"):
        yield ["streams", method]
    yield ["basis"]
    for method in ("deeponet", "fd", "fem"):
        yield ["square", method]
    for method in ("deeponet", "modal"):
        for seed in ("173", "271", "947"):
            yield ["training", method, seed]
    yield ["grids"]
    yield ["repeats"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="new output directory; without this option, print the design",
    )
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    for case in cases():
        print(" ".join(case), flush=True)
        if args.out:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    *case,
                    "--out",
                    str(args.out / "-".join(case)),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
