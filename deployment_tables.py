"""Supplement tables for deployment, checkpoint and repeat experiments."""

import csv
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def result(name):
    return json.loads((DATA / "deployment" / f"{name}.json").read_text())


def square_rows():
    op = result("square-deeponet")
    yield (
        "DeepONet",
        "10",
        op["init_seconds"] + op["training_seconds"],
        op["query_seconds"],
        op["metrics"]["median"],
    )
    for method in ("fd", "fem"):
        record = result("square-" + method)
        for grid, row in record["test"].items():
            targets = ",".join(
                str(round(100 * float(k)))
                for k, v in record["selection"]["selected"].items()
                if v == int(grid)
            )
            yield (
                method.upper() + " " + grid,
                targets or "control",
                row["setup_seconds"],
                row["query_seconds"],
                row["metrics"]["median"],
            )


def display(key):
    if key == "square-accuracy":
        return [
            "Solver",
            r"Target (\%)",
            r"Error (\%)",
            "Setup (ms)",
            r"Query ($\mu$s)",
        ], [
            [
                name,
                t,
                f"{100 * e:.4g}",
                f"{1000 * u:.3f}",
                f"{1e6 * sum(q) / len(q):.1f}",
            ]
            for name, t, u, q, e in square_rows()
        ]
    if key == "square-prefixes":
        counts = [1, 8, 32, 128, 512, 1024]
        return ["Solver", *map(str, counts)], [
            [name, *[f"{u + sum(q[:n]):.4f}" for n in counts]]
            for name, t, u, q, e in square_rows()
        ]
    if key == "checkpoints":
        with (DATA / "training-checkpoints.csv").open() as source:
            data = list(csv.DictReader(source))
        groups = {}
        for row in data:
            k = (row["method"], int(row["seed"]), int(row["updates"]))
            groups.setdefault(k, {})[row["split"]] = row
        return [
            "Model",
            "Seed",
            "Updates",
            "Seconds",
            "Valid.",
            "Fixed",
            "Bank",
            "New",
        ], [
            [
                *k,
                f"{float(v['validation']['training_seconds']):.2f}",
                *[
                    f"{100 * float(v[s]['median']):.2f}"
                    for s in ("validation", "fixed", "bank", "new")
                ],
            ]
            for k, v in sorted(groups.items())
        ]
    if key == "interval-grids":
        r = result("grids")
        rows = []
        for key, z in sorted(r["test"].items()):
            m, stream, n = key.split("/")
            targets = [
                str(round(float(k.split("/")[-1]) * 100))
                for k, v in r["selection"]["selected"].items()
                if k.startswith(m + "/" + stream + "/") and v == int(n)
            ]
            rows.append(
                [
                    m.upper(),
                    stream,
                    ",".join(targets),
                    n,
                    f"{100 * z['metrics']['median']:.4f}",
                    *[
                        f"{1000 * a:.2f}"
                        for a in [
                            z["init_seconds"],
                            z["setup_seconds"],
                            sum(z["query_seconds"]),
                            z["cold_seconds"],
                        ]
                    ],
                ]
            )
        return [
            "Solver",
            "Stream",
            r"Target (\%)",
            "Grid",
            r"Error (\%)",
            "Init.",
            "Factors",
            "Queries",
            "Cold",
        ], rows
    r = result("repeats")
    if key == "square-seeds":
        return [
            "Seed",
            "256: error",
            "sec",
            "1024: error",
            "sec",
            "4096: error",
            "sec",
        ], [
            [
                row["seed"],
                *[
                    v
                    for n in ("256", "1024", "4096")
                    for v in (
                        f"{100 * row['tiers'][n]['median_error']:.2f}",
                        f"{row['tiers'][n]['cold_seconds']:.3f}",
                    )
                ],
            ]
            for row in r["new_seed_rows"]
        ]
    if key == "square-repeats":
        return ["Rep.", "Seed", "Error", "DeepONet", "FEM", "FD"], [
            [
                row["repeat"] + 1,
                row["seed"],
                f"{100 * row['records']['deeponet']['median_error']:.2f}",
                *[
                    f"{row['records'][m]['cold_seconds']:.3f}"
                    for m in ("deeponet", "fem", "fd")
                ],
            ]
            for row in r["repeats"]
        ]
    raise KeyError(key)
