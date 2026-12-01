"""Build manuscript displays from the reconciled tables, without running a solver."""

import csv, json, math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
A = ROOT / "data"
OUT = ROOT / "output"


def read(name):
    return list(csv.DictReader((A / (name + ".csv")).open()))


R = read("workloads")
Q = read("requests")
T = read("targets")
S = read("tests")
F = ["poisson1", "poisson2", "heat"]
M = ["pinn", "gpinn", "adaptive", "deeponet", "fem", "fd"]
N = [1, 8, 32]
L = ["low", "medium", "high"]
names = dict(
    zip(
        F + M,
        [
            "1D Poisson",
            "2D Poisson",
            "1D heat",
            "PINN",
            "gPINN",
            "Adaptive",
            "DeepONet",
            "FEM",
            "FD",
        ],
    )
)


def get(f, m, n, l="medium", s=173):
    return next(
        a
        for a in R
        if [a["family"], a["method"], a["n"], a["level"], a["seed"]]
        == [f, m, str(n), l, str(s)]
    )


def fmt(x, p=3):
    v = format(float(x), f".{p}g")
    if "e" in v:
        a, b = v.split("e")
        return "$" + a + r"\!\times\!10^{" + str(int(b)) + "}$"
    return v


def table(file, header, rows, align=None):
    body = [
        r"\begin{center}\small\setlength{\tabcolsep}{4pt}\begin{tabular}{"
        + (align or "l" + "r" * (len(header) - 1))
        + "}",
        r"\toprule",
        " & ".join(header) + r" \\ \midrule",
    ]
    body += [" & ".join(map(str, row)) + r" \\" for row in rows]
    body += [r"\bottomrule\end{tabular}\end{center}"]
    (OUT / (file + ".tex")).write_text("\n".join(body))


def target(f, n, t, m):
    x = next(
        i
        for i in T
        if [i["family"], i["n"], i["target"], i["method"]] == [f, str(n), str(t), m]
    )
    return fmt(x["elapsed"], 4) if x["elapsed"] else "---"


colors = ["#1863a0", "#d55e00", "#765096", "#00816b", "#b57900", "#253444"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)


def num(x):
    a = f"{float(x):.3g}"
    v = a.split("e")
    return a if len(v) == 1 else "$" + v[0] + r"\!\times\!10^{" + str(int(v[1])) + "}$"


def combined():
    table(
        "combined",
        ["Problem"] + [names[m] for m in M],
        [
            [names[f]]
            + [
                r"\shortstack{"
                + r" \\ ".join(
                    fmt(
                        get(f, m, n)["relative_l2"],
                        3
                        if f == "heat"
                        and n == 32
                        and m in ("gpinn", "adaptive", "deeponet")
                        else 2,
                    )
                    + r" \\ {\scriptsize ("
                    + str(n)
                    + "/"
                    + str(n)
                    + ")}"
                    for n in [1, 32]
                )
                + "}"
                for m in M
            ]
            for f in F
        ],
    )


def sign():
    table(
        "sign",
        ["Family", "Comparator", "Median excess", "95\\% interval", "Larger"],
        [
            [
                names[t["family"]],
                names[t["baseline"]],
                fmt(t["difference"], 4),
                fmt(t["lo"], 4) + " to " + fmt(t["hi"], 4),
                str(t["positive"]) + "/" + str(t["non_tied"]),
            ]
            for t in S
        ],
    )


def frontier():
    table(
        "frontier",
        ["Problem", "$N$", "1\\%", "5\\%", "10\\%", "FEM", "FD"],
        [
            [names[f], n]
            + [target(f, n, t, "deeponet") for t in (0.01, 0.05, 0.1)]
            + [target(f, n, 0.01, m) for m in M[-2:]]
            for f in F
            for n in N
        ],
    )


def resources():
    table(
        "resources",
        ["Family", "Method", "Setup (s)", "Request (ms)", "Total (s)", "RSS (MiB)"],
        [
            [
                names[f] if m == M[0] else "",
                names[m],
                fmt(r["setup"]) if m in M[3:] else "$<10^{-4}$",
                fmt(1000 * float(r["seconds"])),
                fmt(r["elapsed"]),
                round(float(r["rss_MiB"])),
            ]
            for f in F
            for m in M
            for r in [get(f, m, 32)]
        ],
    )


def seeds():
    table(
        "seeds",
        ["Family", "Method", "Seed 173", "Seed 947", "Ratio (947/173)"],
        [
            [
                names[f] if m == "pinn" else "",
                names[m],
                fmt(a),
                fmt(b),
                fmt(float(b) / float(a)),
            ]
            for f in F
            for m in M[:4]
            for a, b in [
                (get(f, m, 32)["relative_l2"], get(f, m, 32, s=947)["relative_l2"])
            ]
        ],
    )


def convergence():
    q = json.loads((A / "qualification.json").read_text())
    table(
        "convergence",
        ["Qualification path", "Coarse", "Middle", "Fine", "$p_1$", "$p_2$"],
        [
            [name]
            + [fmt(v) for v in e]
            + [fmt(math.log2(a / b)) for a, b in zip(e, e[1:])]
            for name, e in q["convergence"].items()
        ],
    )


def distributions():
    fig, axes = plt.subplots(3, 1, figsize=(6, 6.1), layout="constrained")
    for ax, f in zip(axes, F):
        for i, m in enumerate(M):
            e = sorted(
                float(a["relative_l2"])
                for a in Q
                if (a["family"], a["level"], a["n"], a["method"], a["seed"])
                == (f, "medium", "32", m, "173")
            )
            ax.step(
                e, np.arange(1, 33) / 32, where="post", color=colors[i], label=names[m]
            )
        ax.set(xscale="log", ylabel="Fraction ≤ error", title=names[f])
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Relative solution error")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=6,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(OUT / ("distributions.pdf"))
    plt.close(fig)


def ranks():
    fig, axes = plt.subplots(3, 1, figsize=(6, 6), layout="constrained")
    for ax, f in zip(axes, F):
        ranks = np.array(
            [[float(get(f, m, n, l)["rank"]) for n in N for l in L] for m in M]
        )
        ax.imshow(ranks, vmin=1, vmax=6, cmap="Blues_r", aspect="auto")
        for i, j in np.ndindex(ranks.shape):
            ax.text(
                j,
                i,
                int(ranks[i, j]),
                ha="center",
                va="center",
                color="white" if ranks[i, j] < 3.5 else "black",
                fontsize=8,
            )
        ax.set_yticks(range(6), [names[m] for m in M])
        ax.set_xticks(range(9), [str(n) + "/" + l[0].upper() for n in N for l in L])
        ax.set_title(names[f])
        ax.tick_params(length=0)
    fig.savefig(OUT / ("ranks.pdf"))
    plt.close(fig)


def diagnostic(f):
    table(
        "diagnostic-" + f,
        ["Method", "Low error", "Medium error", "High error", "Medium weak RMS"],
        [
            [names[m]]
            + [fmt(get(f, m, 32, l)["relative_l2"], 3) for l in L]
            + [fmt(get(f, m, 32)["weak_rms"], 3)]
            for m in M
        ],
    )


def detail(f, n):
    rows = []
    for l in L:
        for m in M:
            for s in [173, 947] if m in M[:4] else [173]:
                r = get(f, m, n, l, s)
                rows.append(
                    [
                        l[0].upper(),
                        names[m],
                        s,
                        fmt(r["relative_l2"]),
                        fmt(r["weak_rms"]),
                        fmt(r["elapsed"]),
                        fmt(1000 * float(r["seconds"])),
                        round(float(r["rss_MiB"])),
                        int(float(r["rank"])) if r["rank"] else "--",
                    ]
                )
    table(
        "detail-" + f + str(n),
        ["Tier", "Method", "Seed", "$E$", "$W$", "$T$ (s)", "$I$ (ms)", "MiB", "Rank"],
        rows,
    )


def pairs(f):
    C = read("contrasts")
    table(
        "pairs-" + f,
        ["Tier", "$N$", "Comparator", "Paired excess", "95\\% interval"],
        [
            [
                t["level"],
                t["n"],
                names[t["baseline"]],
                fmt(t["difference"], 4),
                fmt(t["lo"], 4) + " to " + fmt(t["hi"], 4),
            ]
            for t in C
            if t["family"] == f
            and t["n"] != "1"
            and t["method"] == "deeponet"
            and t["baseline"] in M[-2:]
        ],
    )


def error_time_plot(f):
    fig, axes = plt.subplots(
        3, 1, figsize=(6.15, 5.6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, n in zip(axes, N):
        for m, c in zip(M, colors):
            for l, mk in zip(L, ["o", "s", "^"]):
                a = get(f, m, n, l)
                ax.scatter(
                    float(a["elapsed"]),
                    float(a["relative_l2"]),
                    marker=mk,
                    color=c,
                    alpha=0.8,
                    s=28,
                )
        ax.set(xscale="log", yscale="log", ylabel="Relative error")
        ax.text(0.02, 0.9, "N = " + str(n), transform=ax.transAxes, va="top")
        ax.grid(alpha=0.24)
    axes[-1].set_xlabel("Total elapsed time (seconds)")
    fig.legend(
        handles=[
            Line2D([], [], color=c, lw=3, label=names[m]) for m, c in zip(M, colors)
        ],
        loc="outside upper center",
        ncol=6,
        fontsize=8,
        frameon=False,
    )
    fig.savefig(OUT / (f + ".pdf"))
    plt.close(fig)


def long_summary(key, title):
    r = read("extension-prefixes")
    d = {(a["stream"], a["method"], int(a["n"])): a for a in r}
    S = ["P4", "fixed", "bank", "new"]
    M = ["deeponet", "modal", "feature", "fd", "fem", "spectral"]
    N = [1, 8, 32, 128, 512, 1024]
    names = dict(
        zip(
            M + S,
            [
                "DeepONet",
                "Modal",
                "Feature",
                "FD",
                "FEM",
                "Spectral",
                "P4",
                "Fixed",
                "Bank",
                "New",
            ],
        )
    )
    colors = ["#285597", "#ab4270", "#814e1b", "#23878a", "#303542", "#719826"]
    table(
        "long-" + title,
        ["Stream"] + [names[m] for m in M],
        [[names[s]] + [num(d[s, m, 1024][key]) for m in M] for s in S],
    )


def long_detail(s):
    r = read("extension-prefixes")
    d = {(a["stream"], a["method"], int(a["n"])): a for a in r}
    S = ["P4", "fixed", "bank", "new"]
    M = ["deeponet", "modal", "feature", "fd", "fem", "spectral"]
    N = [1, 8, 32, 128, 512, 1024]
    names = dict(
        zip(
            M + S,
            [
                "DeepONet",
                "Modal",
                "Feature",
                "FD",
                "FEM",
                "Spectral",
                "P4",
                "Fixed",
                "Bank",
                "New",
            ],
        )
    )
    colors = ["#285597", "#ab4270", "#814e1b", "#23878a", "#303542", "#719826"]
    table(
        "detail-long-" + s,
        [
            "Method",
            "$N$",
            "Cold s",
            "Fit s",
            "Factor s",
            "Factors",
            "Median $E$",
            "90th pct. $E$",
        ],
        [
            [names[m], n]
            + [num(d[s, m, n][k]) for k in ("cold_total", "fit", "factor_s")]
            + [d[s, m, n]["count_factor"]]
            + [num(d[s, m, n][k]) for k in ("median_error", "p90_error")]
            for m in M
            for n in N
        ],
    )


def original_spectral():
    r = read("extension-prefixes")
    d = {(a["stream"], a["method"], int(a["n"])): a for a in r}
    S = ["P4", "fixed", "bank", "new"]
    M = ["deeponet", "modal", "feature", "fd", "fem", "spectral"]
    N = [1, 8, 32, 128, 512, 1024]
    names = dict(
        zip(
            M + S,
            [
                "DeepONet",
                "Modal",
                "Feature",
                "FD",
                "FEM",
                "Spectral",
                "P4",
                "Fixed",
                "Bank",
                "New",
            ],
        )
    )
    colors = ["#285597", "#ab4270", "#814e1b", "#23878a", "#303542", "#719826"]
    table(
        "original-spectral",
        ["Family", "$N$", "Setup ms", "Cold ms", "Median $E$", "90th pct. $E$"],
        [
            [
                s,
                n,
                num(1000 * float(d[s, "original", n]["setup"])),
                num(1000 * float(d[s, "original", n]["cold_total"])),
                num(d[s, "original", n]["median_error"]),
                num(d[s, "original", n]["p90_error"]),
            ]
            for s in ("poisson1", "poisson2", "heat")
            for n in (1, 8, 32)
        ],
    )


def long_times():
    plt.rcdefaults()
    r = read("extension-prefixes")
    d = {(a["stream"], a["method"], int(a["n"])): a for a in r}
    S = ["P4", "fixed", "bank", "new"]
    M = ["deeponet", "modal", "feature", "fd", "fem", "spectral"]
    N = [1, 8, 32, 128, 512, 1024]
    names = dict(
        zip(
            M + S,
            [
                "DeepONet",
                "Modal",
                "Feature",
                "FD",
                "FEM",
                "Spectral",
                "P4",
                "Fixed",
                "Bank",
                "New",
            ],
        )
    )
    colors = ["#285597", "#ab4270", "#814e1b", "#23878a", "#303542", "#719826"]
    fig, axs = plt.subplots(
        2, 2, figsize=(6.15, 5), layout="constrained", sharex=True, sharey=True
    )
    for ax, s in zip(axs.ravel(), S):
        for m, color in zip(M, colors):
            times = [float(d[s, m, n]["cold_total"]) for n in N]
            ok = [float(d[s, m, n]["median_error"]) <= 0.01 for n in N]
            ax.plot(N, times, color=color, lw=1.3)
            for n, t, v in zip(N, times, ok):
                ax.scatter(
                    n,
                    t,
                    s=12,
                    edgecolor=color,
                    facecolor=color if v else "white",
                    lw=1,
                    zorder=5,
                )
        ax.set(xscale="log", yscale="log", title=names[s])
        ax.grid(alpha=0.22)
    for ax in axs[:, 0]:
        ax.set_ylabel("Cold total (s)")
    for ax in axs[-1]:
        ax.set_xlabel("Requests")
        ax.set_xticks([1, 8, 32, 128, 1024], ["1", "8", "32", "128", "1024"])
    fig.legend(
        handles=[Line2D([], [], color=c, label=names[m]) for m, c in zip(M, colors)],
        loc="outside upper center",
        ncol=6,
        fontsize=8,
        frameon=False,
    )
    fig.savefig(OUT / "long-times.pdf")
    plt.close(fig)


def basis_table(stream, kind):
    import statistics

    rows = json.loads((A / "basis.json").read_text())["rows"]

    def num(v):
        if v == 0:
            return "0"
        a, b = f"{v:.2e}".split("e")
        return f"${a}\\!\\times\\!10^{{{int(b)}}}$" if abs(int(b)) >= 2 else f"{v:.3g}"

    def table(head, lines):
        return (
            "\\centering\\small\n\\begin{tabular}{l"
            + "r" * (len(head) - 1)
            + "}\\toprule\n"
            + " & ".join(head)
            + r" \\ \midrule"
            + "\n"
            + "\n".join(" & ".join(line) + r" \\" for line in lines)
            + "\n\\bottomrule\\end{tabular}\n"
        )

    groups = list(dict.fromkeys((r["method"], r["n"]) for r in rows))
    label = {
        "feature": "Feature",
        "sine": "Galerkin",
        "deeponet": "DeepONet",
        "modal": "Modal",
    }
    errs = []
    conds = []
    for method, n in groups:
        rs = [
            a for a in rows if (a["stream"], a["method"], a["n"]) == (stream, method, n)
        ]
        med = lambda k: statistics.median(a[k] for a in rs)
        errs.append(
            [
                label[method],
                str(n),
                *[num(med(k)) for k in ("best", "total", "gap", "best7")],
            ]
        )
        if "raw" in rs[0]:
            row = [label[method], str(n)]
            for key in ("raw", "scaled"):
                rank = [a[key]["rank"] for a in rs]
                row.extend(
                    [
                        num(
                            statistics.median(
                                a[key]["smax"] / a[key]["smin"] for a in rs
                            )
                        ),
                        str(min(rank))
                        if min(rank) == max(rank)
                        else f"{min(rank)}--{max(rank)}",
                    ]
                )
            conds.append(row)
    if kind == "errors":
        (OUT / f"errors-{stream}.tex").write_text(
            table(
                ["Method", "$m$", "Best", "Returned", "Gap", "Best ($10^{-7}$)"], errs
            )
        )
    if kind == "conditioning":
        (OUT / f"conditioning-{stream}.tex").write_text(
            table(
                [
                    "Solver",
                    "$m$",
                    r"Raw $\kappa_2$",
                    "Rank",
                    r"Scaled $\kappa_2$",
                    "Rank",
                ],
                conds,
            )
        )
    if kind == "dimension":
        (OUT / "dimension-new.tex").write_text(
            table(["Method", "$m$", "Best", "Returned"], [row[:4] for row in errs])
        )


def render_display(label, name):
    if name in F:
        return error_time_plot(name)
    if name.startswith("diagnostic-"):
        return diagnostic(name.split("-")[1])
    if name.startswith("pairs-"):
        return pairs(name.split("-")[1])
    if name.startswith("detail-long-"):
        return long_detail(name.split("-")[-1])
    if name.startswith("detail-"):
        family = next(f for f in F if name.startswith("detail-" + f))
        return detail(family, int(name[len("detail-" + family) :]))
    if name in ("long-err", "long-time"):
        return long_summary(
            "median_error" if name == "long-err" else "cold_total", name.split("-")[1]
        )
    if name.startswith(("errors-", "conditioning-", "dimension-")):
        kind, stream = name.split("-")
        return basis_table(stream, kind)
    static = {
        "combined": combined,
        "sign": sign,
        "frontier": frontier,
        "resources": resources,
        "seeds": seeds,
        "convergence": convergence,
        "distributions": distributions,
        "ranks": ranks,
        "original-spectral": original_spectral,
        "long-times": long_times,
    }
    if name in static:
        return static[name]()
    import deployment_tables

    header, rows = deployment_tables.display(name)
    table(name, header, rows)


if __name__ == "__main__":
    from scripts.render import render

    for label in json.loads((ROOT / "catalog.json").read_text()):
        render(label)
