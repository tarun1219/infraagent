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
    require([len(t) for t in tables] == [8, 8], "table dimensions")
    models = list(summary["models"].values())
    names = ["4o", "Mini", "Haiku", "Sonnet"]
    require(len(models) == len(names), "model count")
    bars = re.findall(r"\\lossbar\{\d+\}\{([^}]+)\}\{(\d+)\}", source)
    require(len(bars) == 8, "Figure 1 dimensions")
    for i, m in enumerate(models):
        for j, arm in enumerate(("baseline", "context_label")):
            row = 2*i+j
            label = names[i] if j == 0 else ""
            cells = [[v.strip() for v in table[row].rstrip("\\").split("&")] for table in tables]
            data = m[arm]
            expected = [label, "BC"[j], str(m["n"]), *map(str, data["threshold_counts"])]
            require(cells[0] == expected, f"Table I row {row+1}")
            stage = ("first", "final")[j]
            require(cells[1] == [label, stage.title(), *paired_cells(m, stage)],
                    f"Table II row {row+1}")
            loss = sum(data["threshold_losses"].values())
            require(bars[row] == (names[i] + " " + "BC"[j], str(loss*4)), f"Figure 1 bar {row+1}")
    first, final = (sum(m["context_label"][k] - m["baseline"][k] for m in models)
                    for k in ("first", "final"))
    chart = source.split(r"\begin{picture}(220,108)")[1].split(r"\end{picture}")[0]
    for x, v, start in zip([67,120,173], [first, final-first, final], [0, first, 0]):
        y = 43 + 3*min(start, start+v)
        require(fr"\put({x},{y})" + r"{\rule{20pt}{" + str(abs(v)*3) + "pt}}" in chart,
                f"Figure 2 geometry at {x}")
        line = next(line for line in chart.splitlines() if line.startswith(fr"\put({x+10},"))
        require("$" + f"{v:+d}" + "$" in line, f"Figure 2 label at {x}")


if __name__ == "__main__":
    verify((ROOT/"paper/audit.tex").read_text(),
           json.loads((ROOT/"evidence/summary.json").read_text()))
    print("Both tables and both figures agree with the archived summary.")
