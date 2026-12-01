"""Derive the supplement CSVs from the recorded numerical results."""

import csv
import json
import itertools
import numpy as np
from reconcile import save, ROOT, OUT

DATA = ROOT / "data"


def streams():
    rows = []
    ind = []
    by = {}
    for path in sorted((DATA / "streams").glob("*/result.json")):
        r = json.loads(path.read_text())
        m = r["method"]
        for name, v in r["streams"].items():
            expected = 32 if m == "original" else 1024
            assert len(v["per"]) == len(v["errors"]) == expected
            for i, (err, t, factor) in enumerate(
                zip(v["errors"], v["per"], v["assembly"])
            ):
                ind.append(
                    dict(
                        method=m,
                        stream=name,
                        index=i,
                        error=err,
                        seconds=t,
                        factor_seconds=factor,
                    )
                )
            for n in [1, 8, 32] if m == "original" else [1, 8, 32, 128, 512, 1024]:
                errors = np.array(v["errors"][:n])
                seconds = np.array(v["per"][:n])
                factors = np.array(v["assembly"][:n])
                a = dict(
                    stream=name,
                    method=m,
                    n=n,
                    fit=r["setup"],
                    setup=v["init"],
                    factor_s=float(factors.sum()),
                    count_factor=int(np.count_nonzero(factors)),
                    other_request_s=float((seconds - factors).sum()),
                    warm_increment_median=float(np.median(seconds)),
                    postfit_total=float(v["init"] + seconds.sum()),
                    cold_total=float(r["setup"] + v["init"] + seconds.sum()),
                    median_error=float(np.median(errors)),
                    p90_error=float(np.quantile(errors, 0.9)),
                    frac1=float(np.mean(errors <= 0.01)),
                    frac5=float(np.mean(errors <= 0.05)),
                    frac10=float(np.mean(errors <= 0.1)),
                )
                rows.append(a)
                by[name, m, n] = a
    save("extension-prefixes", rows)
    save("extension-requests", ind)
    cross = []
    for s, m, base, tau in itertools.product(
        ("P4", "fixed", "bank", "new"),
        ("deeponet", "modal"),
        ("fd", "fem", "spectral", "feature"),
        (0.01, 0.05, 0.1),
    ):
        comparable = []
        adv = []
        first = ""
        kind = "not comparable"
        for n in (1, 8, 32, 128, 512, 1024):
            a, b = by[s, m, n], by[s, base, n]
            if max(a["median_error"], b["median_error"]) > tau:
                continue
            comparable.append(n)
            if a["cold_total"] <= b["cold_total"]:
                adv.append(n)
        if comparable:
            kind = "slower at all comparable prefixes"
        if adv:
            first = adv[0]
            kind = (
                "measured reversal"
                if any(i < first for i in comparable)
                else "first comparable advantage"
            )
        cross.append(
            dict(
                stream=s,
                operator=m,
                comparator=base,
                target=tau,
                comparable=";".join(map(str, comparable)),
                no_slower=";".join(map(str, adv)),
                first=first,
                interpretation=kind,
            )
        )
    save("extension-matched", cross)


def seed_targets():
    with (DATA / "workloads.csv").open() as f:
        workloads = list(csv.DictReader(f))
    with (DATA / "targets.csv").open() as f:
        original = {
            (r["family"], r["n"], float(r["target"])): r
            for r in csv.DictReader(f)
            if r["method"] == "deeponet"
        }
    rows = []
    for (family, count, target), recorded in original.items():
        for seed in ("173", "947"):
            candidates = [
                r
                for r in workloads
                if (r["family"], r["n"], r["seed"], r["method"])
                == (family, count, seed, "deeponet")
                and int(r["completed"]) == int(count)
                and float(r["relative_l2"]) <= target
            ]
            best = min(candidates, key=lambda r: float(r["elapsed"]), default={})
            if seed == "173":
                assert best.get("level", "") == recorded["level"]
                assert best.get("elapsed", "") == recorded["elapsed"]
            rows.append(
                dict(
                    family=family,
                    n=count,
                    target=target,
                    seed=seed,
                    level=best.get("level", ""),
                    seconds=best.get("elapsed", ""),
                    median_error=best.get("relative_l2", ""),
                    updates=best.get("steps", ""),
                )
            )
    with (OUT / "table6-by-seed.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def diagnostics():
    rows = json.loads((DATA / "basis.json").read_text())["rows"]
    flat = []
    for row in rows:
        basic = {k: v for k, v in row.items() if not isinstance(v, dict)}
        basic.update(
            {
                k + "_" + n: value
                for k in ("raw", "scaled")
                for n, value in row.get(k, {}).items()
            }
        )
        flat.append(basic)
    save("basis-diagnostics", flat)


def checkpoints():
    rows = []
    for path in sorted((DATA / "deployment").glob("training-*.json")):
        result = json.loads(path.read_text())
        for mark in result["checkpoints"]:
            step = mark["step"]
            for split, data in result["snapshots"][str(step)].items():
                rows.append(
                    dict(
                        method=result["method"],
                        seed=result["seed"],
                        updates=step,
                        split=split,
                        training_seconds=mark["training_seconds"],
                        **data["metrics"],
                    )
                )
    save("training-checkpoints", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    streams()
    seed_targets()
    diagnostics()
    checkpoints()
