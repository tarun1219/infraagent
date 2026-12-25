#!/usr/bin/env python3
"""Check that the counts printed in sqj.tex match the saved evidence. Standard library only."""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]
tex = (H / "sqj.tex").read_text()
S = json.loads((R / "experiments/variants/summary.json").read_text()); V = S["variants"]; A = json.loads((R / "evidence/summary.json").read_text())
flat = re.sub(r"\s+", " ", tex); n = 0
def has(x):
    global n; n += 1; assert x in flat, "not in manuscript: " + x
T, F, M = V["tools"], V["fallback"], V["metadata"]
assert T["same_decision"] == F["same_decision"] == V["variants"] == 112 and T["eligible_accepted"] == T["eligible_variants"] == 109
for name in ("Kubernetes", "Terraform", "Dockerfile"):
    t, f = T["by_language"][name.lower()], F["by_language"][name.lower()]
    has(f"& {t[1]} & {t[1]-t[0]} & 10 of 10 & {f[1]} & {f[1]-f[0]}\\\\")
for name, k in (("Identity", "IDENT"), ("Value", "VALUE"), ("Omission", "OMIT"), ("Link", "LINK")):
    t, f, m = T["by_kind"][k], F["by_kind"][k], M["rejected_of"][k]
    has(f"{name} & & {t[1]} & {t[1]-t[0]} & & {f[1]} & {f[1]-f[0]}\\\\"); has(f"{name} & {m[0]} & {m[1]} &")
for l in ("Dockerfile", "Kubernetes", "Terraform"):
    m = M["rejected_of"][l.lower()]; has(f"{l} & {m[0]} & {m[1]}\\\\")
for t, s in (("0.5", "0.50"), ("0.75", "0.75"), ("0.9", "0.90"), ("1.0", "1.00")):
    c = T["at_" + t]; has(f"{s} & {c['witnesses']} of 30 & {c['eligible']} & {c['rejected']}\\\\")
res = {(r["task"], r["kind"]): r["gate"]["tools"] for r in json.loads((R / "experiments/variants/results.json").read_text())["programs"]}
for t, k in (("tf-011", "VALUE"), ("k8s-031", "VALUE"), ("df-021", "OMIT"), ("df-031", "VALUE"), ("tf-012", "VALUE"), ("tf-031", "VALUE"), ("tf-032", "VALUE"), ("df-042", "VALUE")):
    assert res[t, k]["accept"]; row = re.search(r"\\code\{%s\} & [^&]*& ([\d.]+) & ([\d.]+)\\\\" % t, flat)
    assert (row[1], row[2]) == tuple(f"{res[t, x]['score']:.3f}" for x in ("WITNESS", k)), t; n += 1
X = S["references"]; assert (X["files"], len(X["mismatched"]), X["mismatched_accepted_tools"], X["mismatched_accepted_archive"]) == (32, 15, 15, 12)
C = S["archive"]; assert [C[m]["first_decision_differs"] for m in ("4o", "Mini", "Haiku", "Sonnet")] == [7, 14, 16, 8] and C["Mini"]["first_record_differs"] == 47
assert C["4o"]["k8s-001_scores"] == C["Mini"]["k8s-001_scores"] == [[0.0] * 3] * 2
# archive tables, recomputed from the logs
E = R / "evidence/archive"; arms = {}
for f, m in (("gpt4o", "4o"), ("mini", "Mini")):
    d = json.loads((E / f"{f}.json").read_text()); arms[m] = (d["baseline_results"], d["rag_results"])
for k, v in json.loads((E / "anthropic.json").read_text())["model_results"].items(): arms["Haiku" if "haiku" in k else "Sonnet"] = (v["baseline"], v["rag"])
off = 0
for m, (b, c) in arms.items():
    skip = {r["task_id"] for r in b + c if any("error" in a for a in r["attempts"])}
    b, c = ({r["task_id"]: r for r in x if r["task_id"] not in skip} for x in (b, c))
    for lab, arm in (("Baseline", b), ("Context", c)):
        a = [r["attempts"][0] for r in arm.values()]; off += sum(x["security_score"] * 4 % 1 != 0 for x in a)
        row = "&".join(str(sum(x["syntax_valid"] and x["schema_valid"] and x["security_score"] >= t for x in a)) for t in (0, .5, .75, .9, 1))
        has(f"{lab} &{len(a)}&{row}\\\\")
    for st, g in (("First", lambda r: r["attempts"][0]["functional_correct"]), ("Final", lambda r: r["final_functional"])):
        L = sum(g(b[t]) and not g(c[t]) for t in b); W = sum(g(c[t]) and not g(b[t]) for t in b)
        has(f"& {st} & {sum(map(g, b.values()))} & {sum(map(g, c.values()))} & {L}/{W} &")
assert off == 347
print(n, "manuscript values and all summary assertions verified.")
