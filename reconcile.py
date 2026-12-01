"""Reconcile saved artifacts and compute the frozen contrasts; no solver imports."""

import json, csv, itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, binomtest
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = Path("output/reconciled")


def save(name, rows):
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = []
    rows = []
    data = {}
    for r in json.loads((ROOT / "data/benchmark.json").read_text()):
        j = r["parameters"]
        assert list(range(j["n"])) == [a["index"] for a in r["rows"]] and all(
            a["status"] == "ok" for a in r["rows"]
        )
        summary = dict(
            **j,
            completed=r["completed"],
            elapsed=r["elapsed_seconds"],
            setup=r["setup_seconds"],
            rss_MiB=r["peak_process_rss_bytes"] / 2**20,
        )
        for k in (
            "relative_l2",
            "weak_rms",
            "instance_preparation_seconds",
            "solve_query_seconds",
            "seconds",
            "steps",
        ):
            summary[k] = median(a[k] for a in r["rows"])
        cells.append(summary)
        rows.extend(dict(**j, **a) for a in r["rows"])
        data[tuple(j[k] for k in ("family", "level", "n", "method", "seed"))] = (
            np.array([a["relative_l2"] for a in r["rows"]])
        )
    assert len(rows) == 3690
    contrasts = []
    tests = []
    targets = []
    for f in ["poisson1", "poisson2", "heat"]:
        for n in (1, 8, 32):
            for l in ("low", "medium", "high"):
                group = [
                    a
                    for a in cells
                    if (a["family"], a["n"], a["level"], a["seed"]) == (f, n, l, 173)
                ]
                for a, rank in zip(group, rankdata([a["relative_l2"] for a in group])):
                    a["rank"] = rank
                ix = (
                    np.random.default_rng(301).integers(n, size=(10000, n))
                    if n > 1
                    else None
                )
                for m, b in itertools.combinations([a["method"] for a in group], 2):
                    diff = data[f, l, n, m, 173] - data[f, l, n, b, 173]
                    ci = (
                        np.percentile(np.median(diff[ix], axis=1), [2.5, 97.5])
                        if n > 1
                        else ("", "")
                    )
                    pair = dict(
                        family=f,
                        level=l,
                        n=n,
                        method=m,
                        baseline=b,
                        difference=np.median(diff),
                        lo=ci[0],
                        hi=ci[1],
                    )
                    contrasts.append(pair)
                    if (
                        l == "medium"
                        and n == 32
                        and m == "deeponet"
                        and b in ("fem", "fd")
                    ):
                        positive = sum(diff > 0)
                        nn = sum(diff != 0)
                        tests.append(
                            dict(
                                **pair,
                                positive=int(positive),
                                non_tied=int(nn),
                                p=binomtest(positive, nn).pvalue,
                            )
                        )
            for target in (0.01, 0.05, 0.10):
                for m in ("deeponet", "fem", "fd"):
                    a = min(
                        (
                            a
                            for a in cells
                            if (a["family"], a["n"], a["seed"], a["method"])
                            == (f, n, 173, m)
                            and a["relative_l2"] <= target
                        ),
                        key=lambda a: a["elapsed"],
                        default=None,
                    )
                    targets.append(
                        dict(
                            family=f,
                            n=n,
                            target=target,
                            method=m,
                            level=a["level"] if a else "",
                            elapsed=a["elapsed"] if a else "",
                        )
                    )
    adj = 0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        adj = max(adj, (6 - i) * t["p"])
        t["holm"] = min(1, adj)
    assert len(tests) == 6
    for c in cells:
        c.setdefault("rank", "")
    for name, table in [
        ("requests", rows),
        ("workloads", cells),
        ("contrasts", contrasts),
        ("tests", tests),
        ("targets", targets),
    ]:
        save(name, table)


if __name__ == "__main__":
    main()
