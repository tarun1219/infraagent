"""Check manuscript numbers using the published summary only."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def direction_interval(wins, losses):
    """95% Clopper-Pearson interval for C wins conditional on disagreement."""
    n = wins + losses
    if not n:
        return None

    def lower(k):
        if not k:
            return 0.
        lo, hi = 0., 1.
        for _ in range(60):
            p = (lo + hi) / 2
            tail = sum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(k, n+1))
            if tail < .025:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return lower(wins), 1 - lower(losses)


def paired_cells(m, stage):
    s = m[stage]
    w, l = s["gain"], s["loss"]
    interval = direction_interval(w, l)
    bounds = "NA" if interval is None else "--".join(f"{100*x:.1f}" for x in interval)
    return [f"{m['baseline'][stage]}/{m['context_label'][stage]}", f"{l}/{w}",
            f"{100*(w-l)/m['n']:+.1f}" if w != l else "0.0",
            bounds, f"{s['exact_p']:.3f}"]


def verify(source, summary):
    def require(ok, label):
        if not ok:
            raise ValueError("Paper mismatch: " + label)

    tables = [part.split(r"\bottomrule")[0].split(r"\midrule")[1].strip().splitlines()
              for part in source.split(r"\begin{tabular}")[1:]]
    require([len(t) for t in tables] == [4, 8, 8, 5], "table dimensions")
    def fields(line):
        return [x.strip() for x in line.rstrip("\\").split("&")]

    for level, line in enumerate(tables[3], 1):
        d = summary["by_difficulty"][str(level)]
        change = d["final"][1] - d["final"][0]
        require(fields(line) == [str(level), str(d["n"]),
                                 "/".join(map(str, d["first"])),
                                 "/".join(map(str, d["final"])),
                                 f"{change:+d}" if change else "0"], f"Table IV level {level}")
    reduced = summary["without_mini"]
    b, c = reduced["first"]
    fb, fc = reduced["final"]
    require(f'Excluding Mini leaves {reduced["n"]} pairs. B and C pass {b} and {c} first '
            f'attempts, then {fb} and {fc} final attempts.' in source, "Mini exclusion")
    tables = tables[1:3]
    models = list(summary["models"].values())
    names = ["4o", "Mini", "Haiku", "Sonnet"]
    require(len(models) == len(names), "model count")
    omissions = []
    for omitted in range(len(models)):
        delta = [sum(m["context_label"][key] - m["baseline"][key]
                     for i, m in enumerate(models) if i != omitted)
                 for key in ("first", "final")]
        omissions.append(f"({delta[0]:+d},{delta[1]:+d})")
    require("first and final differences $C-B$ are $" + "$, $".join(omissions[:3])
            + "$ and $" + omissions[3] + "$" in source, "single-model omissions")
    bars = re.findall(r"\\lossbar\{\d+\}\{([^}]+)\}\{(\d+)\}", source)
    require(len(bars) == 8, "Figure 1 dimensions")
    for i, m in enumerate(models):
        for j, arm in enumerate(("baseline", "context_label")):
            row = 2*i+j
            label = names[i] if j == 0 else ""
            cells = [[v.strip() for v in table[row].rstrip("\\").split("&")] for table in tables]
            data = m[arm]
            expected = [label, "BC"[j], str(m["n"]), *map(str, data["threshold_counts"])]
            require(cells[0] == expected, f"Table II row {row+1}")
            stage = ("first", "final")[j]
            require(cells[1] == [label, stage.title(), *paired_cells(m, stage)],
                    f"Table III row {row+1}")
            loss = sum(data["threshold_losses"].values())
            require(bars[row] == (names[i] + " " + "BC"[j], str(loss*4)), f"Figure 1 bar {row+1}")
    b, c = (models[0][arm]["threshold_counts"] for arm in ("baseline", "context_label"))
    points = re.findall(r"\\contrast\{\d+\}\{([^}]+)\}\{([^}]+)\}", source)
    require(points == [(f"{t:.2f}", f"{y-x:+d}") for t, x, y in
                       zip(summary["first_thresholds"], b, c)], "Figure 2 contrast")
    first, final = (sum(m["context_label"][k] - m["baseline"][k] for m in models)
                    for k in ("first", "final"))
    chart = source.split(r"\begin{picture}(220,108)")[1].split(r"\end{picture}")[0]
    for x, v, start in zip([67,120,173], [first, final-first, final], [0, first, 0]):
        y = 43 + 3*min(start, start+v)
        require(fr"\put({x},{y})" + r"{\color{" + ("teal" if x == 120 else "ink") + r"}\rule{20pt}{" + str(abs(v)*3) + "pt}}" in chart,
                f"Figure 3 geometry at {x}")
        line = next(line for line in chart.splitlines() if line.startswith(fr"\put({x+10},"))
        require("$" + f"{v:+d}" + "$" in line, f"Figure 3 label at {x}")


if __name__ == "__main__":
    verify((ROOT/"paper/audit.tex").read_text(),
           json.loads((ROOT/"evidence/summary.json").read_text()))
    print("Numerical tables, all four omissions and three figures agree with the archived summary.")
