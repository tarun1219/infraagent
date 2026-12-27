"""Check the journal manuscript against saved evidence only. Python 3.10+."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/variants"))
from audit import audit
from check_paper import direction_interval
import summarize

TEX = (HERE / "sqj.tex").read_text(encoding="utf-8")
MANIFEST = json.loads((HERE / "manifest.json").read_text())
RESULTS = ROOT / "experiments/variants"
KINDS = {"Identity": "IDENT", "Value": "VALUE", "Omission": "OMIT", "Link": "LINK"}


def require(ok, what):
    if not ok:
        raise ValueError(f"Verification failed: {what}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def printed(*args):
    row = " & ".join(map(str, args)) + r"\\"
    clean = lambda s: re.sub(r"\s+", "", s)
    require(clean(row) in clean(TEX), row)


def verify_files():
    for name, expected in MANIFEST["sha256"].items():
        require(digest(ROOT / name) == expected, name)
    base = MANIFEST["reference_baseline"]
    full = ROOT / base["path"]
    if full.exists():
        require(digest(full) == base["sha256"], full)
        rows = json.loads(full.read_text())["per_task"]
        labels = {r["task_id"]: r["functional_correct"] for r in rows
                  if r["task_id"] != "Dockerfile"}
        require(labels == base["by_file_stem"], "reference projection")
    for path in ("sqj.tex", "references.bib"):
        require((HERE / path).is_file(), path)
    abstract = TEX.split(r"\begin{abstract}[en]")[1].split(r"\end{abstract}")[0]
    fields = re.findall(r"\\textbf\{(\w+)\}:", abstract)
    require(fields == "Context Gap Objective Method Contributions Limitations Implications".split()
            and len(abstract.split()) <= 360, "structured abstract")
    cites = {k for group in re.findall(r"\\cite\{([^}]+)\}", TEX) for k in group.split(",")}
    bib = (HERE / "references.bib").read_text()
    require(cites == set(re.findall(r"@\w+\{(\w+),", bib)), "reference keys")
    for doi in re.findall(r"doi=\{([^}]+)\}", bib):
        require("url={https://doi.org/" + doi + "}" in bib, doi)


def verify_corpus(d):
    tasks = [t for f in sorted((ROOT / "iachench/tasks").glob("*_tasks.json"))
             for t in json.loads(f.read_text())]
    sample, seen = {}, Counter()
    for t in tasks:
        key = t["language"], t["difficulty"]
        seen[key] += 1
        if seen[key] <= 2:
            sample[t["task_id"]] = t
    require(len(seen) == 15 and set(seen.values()) == {10}, "task strata")
    p = d["programs"]
    by_key = {(r["task"], r["kind"]): r for r in p}
    w = {r["task"]: r for r in p if r["kind"] == "WITNESS"}
    v = [r for r in p if r["kind"] != "WITNESS"]
    require(len(by_key) == len(p) == 142 and w.keys() == sample.keys(), "corpus")
    require(Counter(x["kind"] for x in v) == dict(IDENT=30, VALUE=30, OMIT=30, LINK=22),
            "fault counts")
    for r in p:
        for obs in r["gate"].values():
            require(obs["syntax"] and obs["schema"], "structural flags")
            require(obs["accept"] == (obs["score"] >= .5), "stored gate decision")
        require(r["gate"]["fallback"]["score"] == 1, "fallback")
    corpus = TEX.split(r"\endfoot")[1].split(r"\end{longtable}")[0]
    cells = [row.strip().split(" & ") for row in corpus.strip().split(r"\\") if row.strip()]
    require(len(cells) == len(w), "appendix size")
    for i, row in enumerate(cells):
        task = list(w)[i]
        require(row[0] == r"\code{" + task + "}" and len(row) == 5, task)
        for kind, cell in zip(KINDS.values(), row[1:]):
            phrase = by_key.get((task, kind), {}).get("phrase", "--")
            plain = re.sub(r"\\allowbreak *", "", cell).replace("{}", "")
            plain = plain.replace(r"\_", "_").replace(r"\%", "%")
            require(plain == phrase, (task, kind, plain, phrase))
            require(phrase == "--" or phrase in sample[task]["prompt"], (task, phrase))
    return w, v, by_key


def metrics(w, v, accept, keep=None):
    eligible = {k for k, x in w.items() if accept(x) and (keep is None or k in keep)}
    edits = [x for x in v if x["task"] in eligible]
    caught = [x for x in edits if not accept(x)]
    return len(eligible), len({x["task"] for x in caught}), len(edits), len(caught)


def verify_thresholds(w, v):
    obs = lambda x: x["gate"]["tools"]
    score = lambda x: obs(x)["score"]
    passed = lambda x: obs(x)["accept"]
    meta = lambda x: x["metadata"]
    scores = sorted(set(map(score, list(w.values()) + v)))
    intervals = [(score(x), score(w[x["task"]])) for x in v]
    overlap = [sum(lo < t <= hi for lo, hi in intervals) for t in scores]
    best = scores[overlap.index(max(overlap))]
    require(len(scores) == 27 and scores[-1] == 1 and max(overlap) == 4 and
            scores[scores.index(best)-1] == .9673 and best == .9674, "cutoff maximum")
    require(sum(a == b for a, b in intervals) == 96 and
            sum(a < b for a, b in intervals) == 15, "score directions")
    require(sum(score(x) < 1 for x in v) == 72, "unconditional rejections")
    for threshold in (.5, .75, .9, 1., best, None):
        rule = meta if threshold is None else lambda x: score(x) >= threshold
        label = "Metadata alone" if threshold is None else f"Gate {threshold:.2f}"
        if threshold == best:
            label = f"Gate {best:.4f}"
        n, tasks, m, hits = metrics(w, v, rule)
        printed(label, f"{n}/30", f"{tasks}/{n}", f"{hits}/{m}")
    common = {i for i, x in w.items() if passed(x) and meta(x)}
    require(metrics(w, v, meta, common) == (24, 22, 91, 37) and
            metrics(w, v, passed, common) == (24, 0, 91, 0), "matched tasks")
    def triple(row):
        return tuple(obs(row)[k] for k in ("syntax", "schema", "score"))
    matched = [x for x in v if x["task"] in common]
    tied = [x for x in matched if triple(x) == triple(w[x["task"]])]
    changed = [x for x in matched if triple(x) != triple(w[x["task"]])]
    for label, rows in (("Identical", tied), ("Different", changed), ("All matched edits", matched)):
        rejected = sum(not meta(x) for x in rows)
        printed(label, rejected, len(rows) - rejected, len(rows))
    caught = [x for x in tied if not meta(x)]
    require((len(tied), len(caught), len({x["task"] for x in caught})) == (79, 31, 20),
            "equal-input metadata detections")
    require(sum(not meta(x) for x in matched) - len(changed) == 25, "minimum count gap")
    require(Counter(x["language"] for x in caught) ==
            {"dockerfile": 14, "kubernetes": 11, "terraform": 6}, "matched languages")
    require(Counter(x["kind"] for x in caught) ==
            {"OMIT": 11, "VALUE": 10, "IDENT": 9, "LINK": 1}, "matched classes")
    example = [w["k8s-011"]] + [x for x in matched if x["task"] == "k8s-011"
                                 and x["kind"] in {"VALUE", "LINK"}]
    require({x["kind"]: (triple(x), meta(x)) for x in example} ==
            {kind: ((True, True, .9674), kind != "VALUE")
             for kind in ("WITNESS", "VALUE", "LINK")}, "replica and selector contrast")
    print("Matched edits: 31 metadata detections across 20 tasks with identical gate inputs.")
    empty = [x["task"] for x in list(w.values()) + v if not(obs(x)["passed"] + obs(x)["failed"])]
    require(empty == ["k8s-032"] * 5, "zero scanner checks")
    dummy = {"df-041", "df-042"}
    for omit, n, m in [(set(empty), 28, 105), (dummy, 27, 101), (dummy | set(empty), 26, 97)]:
        require(metrics(w, v, passed, w.keys() - omit) == (n, 0, m, 0), omit)
    print(f"All {len(scores)} score boundaries checked. Maximum {max(overlap)} at {best}.")


def verify_tables(d, by_key):
    saved = json.loads((RESULTS / "summary.json").read_text())
    v = summarize.variants(d)
    require(v == saved["variants"] and d["meta"] == MANIFEST["recorded_variant_environment"],
            "variant summary and tool versions")
    tools, fallback = v["tools"], v["fallback"]
    require(tools["same_decision"] == fallback["same_decision"] == 112, "pair decisions")
    for dim, labels in (("language", {l: l.lower() for l in ("Kubernetes", "Terraform", "Dockerfile")}),
                        ("kind", KINDS)):
        for label, key in labels.items():
            cells = [label]
            for group_name, group in (("tools", tools), ("fallback", fallback)):
                accepted, total = group["by_" + dim][key]
                n = sum(r["gate"][group_name]["accept"] for r in d["programs"]
                        if r["language"] == key and r["kind"] == "WITNESS")
                cells.extend([f"{n} of 10" if dim == "language" else "", total, total-accepted])
            printed(*cells)
    printed("All", "29 of 30", 109, 0, "30 of 30", 112, 0)
    hits = v["metadata"]["rejected_of"]
    for label, lang in zip(("Omission", "Value", "Identity", "Link"),
                           ("Dockerfile", "Kubernetes", "Terraform", "")):
        printed(label, *hits[KINDS[label]], lang, *hits.get(lang.lower(), ("", "")))
    for task in ("tf-011", "k8s-031", "df-021", "df-031", "tf-012", "tf-031", "tf-032", "df-042"):
        k = "OMIT" if task == "df-021" else "VALUE"
        scores = [by_key[task, a]["gate"]["tools"] for a in ("WITNESS", k)]
        row = re.search(r"\\code\{" + task + r"\} & [^&]*& ([\d.]+) & ([\d.]+)\\\\", TEX)
        require(all(x["accept"] for x in scores) and row and
                row.groups() == tuple(f"{x['score']:.3f}" for x in scores), task)
    refs = saved["references"]["mismatched"]
    labels = MANIFEST["reference_baseline"]["by_file_stem"]
    require(len(d["references"]) == len(labels) == 32 and len(refs) == 15, "reference count")
    for row in d["references"]:
        path, = (ROOT / "reference_solutions").rglob(row["file"])
        require(row["sha256"] == digest(path), path)
        image = summarize.IMAGE.get(row["task"])
        missing = row["missing_required_resources"] or (
            image and not re.search(r"(?m)^FROM (?:--\S+ )?" + re.escape(image), path.read_text()))
        require(bool(missing) == (path.name in {x[0] for x in refs}), path.name)
        if missing:
            require(all(g["accept"] for g in row["gate"].values()), path.name)
    require(sum(labels[Path(x[0]).stem] for x in refs) == 12, "baseline passes")


def verify_archive():
    summary = audit()
    require(summary == json.loads((ROOT / "evidence/summary.json").read_text()), "archive summary")
    labels = ("4o", "Mini", "Haiku", "Sonnet")
    models = {name: summary["models"][key] for name, key in zip(labels, (
        "gpt-4o", "gpt-4o-mini", "claude-haiku-4-5-20251001", "claude-sonnet-4-5-20250929"))}
    arms = ("baseline", "context_label")
    archive = summarize.archive()
    require(archive["Mini"]["first_record_differs"] == 47, "Mini input differences")
    for name, model in models.items():
        n = model["n"]
        require(model["excluded"] == (["k8s-050"] if name == "Haiku" else []), name)
        a, b = [model[k]["attempts"] for k in arms]
        printed(name, 300, 150-n, n, a, b, a+b)
        for key, label in zip(arms, ("Baseline", "Context")):
            arm = model[key]
            printed(name if key == "baseline" else "", label, n, *arm["threshold_counts"])
            lang = "terraform" if name in ("4o", "Mini") else "dockerfile"
            count = arm["threshold_losses"][lang]
            require(count == sum(arm["threshold_losses"].values()) and
                    f"({count},{name} {label.lower()})" in TEX, (name, label, count))
        for stage in ("first", "final"):
            st = model[stage]
            loss, gain = st["loss"], st["gain"]
            delta = f"${100*(gain-loss)/n:+.1f}$" if gain != loss else "0.0"
            printed(name if stage == "first" else "", stage.title(), model["baseline"][stage],
                    model["context_label"][stage], f"{loss}/{gain}", delta, f"{st['exact_p']:.3f}")
        switches = model["first"]["loss"] + model["first"]["gain"]
        lo, hi = direction_interval(switches, n-switches)
        p = switches/n
        coord = f"({name},{100*p:.2f}) += (0,{100*(hi-p):.2f}) -= (0,{100*(p-lo):.2f})"
        require(coord in TEX and switches == archive[name]["first_decision_differs"], coord)
    def totals(key, omit=""):
        return [sum(m[a][key] for label, m in models.items() if label != omit) for a in arms]
    for omit in labels:
        b, c = totals("first", omit)
        x, y = totals("final", omit)
        require(b > c and x < y, omit)
    require(totals("first") == [545, 536] and totals("final") == [570, 576], "reversal")
    require(totals("attempts") == [685, 692], "scored attempts")
    printed("All", "1,200", 1, 599, 685, 692, "1,377")
    require(sum(totals("off_quarter_grid")) == 347, "score grid")
    require(f"{100*direction_interval(0, 29)[1]:.1f}" in TEX, "task interval")


if __name__ == "__main__":
    verify_files()
    data = json.loads((RESULTS / "results.json").read_text())
    witnesses, variants, records = verify_corpus(data)
    verify_thresholds(witnesses, variants)
    verify_tables(data, records)
    verify_archive()
    print("Verified 142 programs, 112 appendix phrases, 32 references, 599 retained pairs,")
    print("numerical results tables and both figures. No generation, deployment or scans.")
