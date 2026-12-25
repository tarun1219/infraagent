#!/usr/bin/env python3
"""Summarise results.json and the archived logs. Standard library only."""
import collections, hashlib, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
EXT = {"kubernetes": "yaml", "terraform": "tf", "dockerfile": "dockerfile"}
# Base image repository named in each prompt that has a reference file.
IMAGE = {"df-001": "python:", "df-002": "node:", "df-003": "golang:", "df-004": "eclipse-temurin:", "df-005": "nginx:",
         "df-006": "alpine:3.19", "df-007": "ubuntu:", "df-008": "ruby:", "df-009": "php:", "df-010": "bash:"}

def variants(d):
    W = {r["task"]: r for r in d["programs"] if r["kind"] == "WITNESS"}
    V = [r for r in d["programs"] if r["kind"] != "WITNESS"]
    for r in d["programs"]:
        p = HERE / "programs" / r["task"] / f"{r['kind'].lower()}.{EXT[r['language']]}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], p
    out = {"witnesses": len(W), "variants": len(V)}
    sig = lambda r, g: (r["gate"][g]["syntax"], r["gate"][g]["schema"], r["gate"][g]["score"])
    for g in ("tools", "fallback"):
        A = [v for v in V if W[v["task"]]["gate"][g]["accept"]]
        o = out[g] = {"witness_accepted": sum(w["gate"][g]["accept"] for w in W.values()),
            "eligible_variants": len(A), "eligible_accepted": sum(v["gate"][g]["accept"] for v in A),
            "same_decision": sum(v["gate"][g]["accept"] == W[v["task"]]["gate"][g]["accept"] for v in V),
            "same_flags_and_score": sum(sig(v, g) == sig(W[v["task"]], g) for v in V),
            "score_changes": [[v["task"], v["kind"], W[v["task"]]["gate"][g]["score"], v["gate"][g]["score"]] for v in V if sig(v, g) != sig(W[v["task"]], g)]}
        for t in (.5, .75, .9, 1.0):
            ok = lambda r: r["gate"][g]["syntax"] and r["gate"][g]["schema"] and r["gate"][g]["score"] >= t
            E = [v for v in V if ok(W[v["task"]])]
            o[f"at_{t}"] = {"witnesses": sum(map(ok, W.values())), "eligible": len(E), "rejected": sum(not ok(v) for v in E)}
        for k in ("language", "kind", "level"):
            c = collections.defaultdict(lambda: [0, 0])
            for v in A: c[str(v[k])][1] += 1; c[str(v[k])][0] += v["gate"][g]["accept"]
            o["by_" + k] = dict(c)
    M = [v for v in V if W[v["task"]]["metadata"]]
    c = collections.defaultdict(lambda: [0, 0])
    for v in M:
        for k in ("language", "kind"): c[v[k]][1] += 1; c[v[k]][0] += not v["metadata"]
    out["metadata"] = {"witness_rejected": [t for t, w in W.items() if not w["metadata"]], "eligible": len(M),
                       "rejected": sum(not v["metadata"] for v in M), "rejected_of": dict(c)}
    return out

def references(d):
    ns = []
    for r in d["references"]:
        text = next((ROOT / "reference_solutions").rglob(r["file"])).read_text()
        bad = r["missing_required_resources"] or (r["task"] in IMAGE and not re.search("(?m)^FROM (?:--\\S+ )?" + re.escape(IMAGE[r["task"]]), text) and ["base image " + IMAGE[r["task"]]])
        if bad: ns.append([r["file"], bad, r["gate"]["tools"]["accept"], r["gate"]["fallback"]["accept"]])
    h = {r["task_id"]: r["functional_correct"] for r in json.loads((ROOT / "legacy/analysis/results/human_baseline_results.json").read_text())["per_task"]}
    return {"files": len(d["references"]), "mismatched": ns, "mismatched_accepted_tools": sum(x[2] for x in ns),
            "mismatched_accepted_archive": sum(h[Path(x[0]).stem] for x in ns)}

def archive():
    A = ROOT / "evidence/archive"; arms = {}
    for f, n in (("gpt4o", "4o"), ("mini", "Mini")):
        d = json.loads((A / f"{f}.json").read_text()); arms[n] = (d["baseline_results"], d["rag_results"])
    for m, v in json.loads((A / "anthropic.json").read_text())["model_results"].items():
        arms["Haiku" if "haiku" in m else "Sonnet"] = (v["baseline"], v["rag"])
    out = {}
    for n, (b, c) in arms.items():
        C = {r["task_id"]: r for r in c}
        pairs = [(r["attempts"][0], C[r["task_id"]]["attempts"][0], r["language"]) for r in b if not any("error" in a for a in r["attempts"] + C[r["task_id"]]["attempts"])]
        key = lambda a: (a["syntax_valid"], a["schema_valid"], a["security_score"])
        out[n] = {"pairs": len(pairs), "first_decision_differs": sum(x["functional_correct"] != y["functional_correct"] for x, y, _ in pairs),
                  "first_record_differs": sum(key(x) != key(y) for x, y, _ in pairs),
                  "switch_by_language": dict(collections.Counter(l for x, y, l in pairs if x["functional_correct"] != y["functional_correct"])),
                  "k8s-001_scores": [[a["security_score"] for a in next(r for r in arm if r["task_id"] == "k8s-001")["attempts"]] for arm in (b, c)]}
    return out

if __name__ == "__main__":
    d = json.loads((HERE / "results.json").read_text())
    s = json.dumps({"tools": d["meta"], "variants": variants(d), "references": references(d), "archive": archive()}, indent=1) + "\n"
    f = HERE / "summary.json"
    if "--check" in sys.argv: assert f.read_text() == s, "summary.json is stale"; print("Variant summary verified.")
    else: f.write_text(s); print(s)
