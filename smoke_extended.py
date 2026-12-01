"""Check the high-budget heat workloads, deployment trajectory and basis diagnostics."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time
from smoke import DATA, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=False)
    report = []
    started = time.monotonic()

    def compare(description, a, b, rtol=1e-8, atol=1e-12):
        ok = math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
        report.append(
            dict(measurement=description, reference=a, recomputed=b, passed=ok)
        )
        print(description, a, b, "PASS" if ok else "DIFF", flush=True)

    with (DATA / "workloads.csv").open() as source:
        workloads = list(csv.DictReader(source))
    for method in ("gpinn", "pinn", "adaptive"):
        r = run(folder, "benchmark", ["heat", method, "high", 32, 173])
        ref = next(
            x
            for x in workloads
            if (x["family"], x["method"], x["level"], x["n"], x["seed"])
            == ("heat", method, "high", "32", "173")
        )
        compare(method + " complete requests", 32, r["completed"], 0, 0)
        for metric in ("relative_l2", "weak_rms"):
            compare(
                method + " high " + metric,
                float(ref[metric]),
                statistics.median(v[metric] for v in r["rows"]),
            )
        print(
            "Timing only:",
            method,
            "recorded",
            ref["elapsed"],
            "s; rerun",
            r["elapsed_seconds"],
            "s",
            flush=True,
        )
    r = run(folder, "training", ["deeponet", 173])
    ref = json.loads((DATA / "deployment/training-deeponet-s173.json").read_text())
    for step, splits in ref["snapshots"].items():
        for split, v in splits.items():
            compare(
                f"DeepONet {step} {split}",
                v["metrics"]["median"],
                r["snapshots"][step][split]["metrics"]["median"],
                2e-8,
                1e-11,
            )
    r = run(folder, "square", ["deeponet"])
    ref = json.loads((DATA / "deployment/square-deeponet.json").read_text())
    compare(
        "square deployment median",
        ref["metrics"]["median"],
        r["metrics"]["median"],
        2e-8,
        1e-11,
    )
    ref = json.loads((DATA / "basis.json").read_text())["rows"]
    rows = run(folder, "basis", [])["rows"]
    compare("basis row count", len(ref), len(rows), 0, 0)
    for k in ("best", "best7", "total", "gap", "outside"):
        n = sum(
            (a["stream"], a["i"], a["method"], a["n"])
            == (b["stream"], b["i"], b["method"], b["n"])
            and math.isclose(a[k], b[k], rel_tol=2e-8, abs_tol=1e-11)
            for a, b in zip(ref, rows)
        )
        compare(f"basis matched {k} scores", len(ref), n, 0, 0)
    (folder / "comparison.json").write_text(
        json.dumps(
            dict(elapsed_seconds=time.monotonic() - started, comparisons=report),
            indent=2,
        )
        + "\n"
    )
    return not all(r["passed"] for r in report)


if __name__ == "__main__":
    raise SystemExit(main())
