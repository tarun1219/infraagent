"""Offline paired analysis of archived attempt logs. Standard library only."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/archive"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    for name in ("gpt4o", "mini", "anthropic"):
        d = json.loads((ARCHIVE / (name + ".json")).read_text())
        if "model_results" in d:
            for model, data in d["model_results"].items():
                yield model, data["baseline"], data["rag"]
        else:
            yield d["meta"]["model"], d["baseline_results"], d["rag_results"]


def index(rows, rag, tasks, model):
    out = {}
    for r in rows:
        key = r["task_id"]
        check(key not in out and key in tasks, key)
        check(r["use_rag"] is rag and r.get("model", model) == model, key)
        check(all(r[k] == tasks[key][k] for k in ("language", "difficulty")), key)
        attempts = r["attempts"]
        check(1 <= len(attempts) <= 3, key)
        for i, a in enumerate(attempts, 1):
            check(a["attempt"] == i, key)
            if "error" in a:
                continue
            check(0 <= a["security_score"] <= 1, key)
            check(a["functional_correct"] == gate(a, .5), key)
        last = [a for a in attempts if "error" not in a][-1]
        check(all(last[k] == r["final_" + k] for k in
                  ("syntax_valid", "schema_valid", "security_score")), key)
        check(last["functional_correct"] == r["final_functional"], key)
        out[key] = r
    check(out.keys() == tasks.keys(), "Task mismatch")
    return out


def gate(a, threshold):
    return a["syntax_valid"] and a["schema_valid"] and a["security_score"] >= threshold


def exact(loss, gain):
    n = loss + gain
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(loss, gain)+1)) / 2**n)


def describe(rows):
    first = [r["attempts"][0] for r in rows]
    return dict(first=sum(a["functional_correct"] for a in first),
                final=sum(r["final_functional"] for r in rows),
                attempts=sum(len(r["attempts"]) for r in rows),
                off_quarter_grid=sum(a["security_score"]*4 % 1 != 0 for a in first),
                terraform_unique_scores=sorted({r["attempts"][0]["security_score"] for r in rows
                                                if r["language"] == "terraform"}),
                threshold_losses={lang: sum(gate(r["attempts"][0], .5) and not gate(r["attempts"][0], .75)
                                            for r in rows if r["language"] == lang)
                                  for lang in ("kubernetes", "terraform", "dockerfile")},
                mean_score=round(statistics.mean(r["final_security_score"] for r in rows), 6),
                threshold_counts=[sum(gate(a, t) for a in first) for t in (0, .5, .75, .9, 1)],
                first_by_language={lang: sum(r["attempts"][0]["functional_correct"]
                                            for r in rows if r["language"] == lang)
                                   for lang in ("kubernetes", "terraform", "dockerfile")})


def audit():
    items = [t for p in sorted((ROOT/"iachench/tasks").glob("*_tasks.json"))
             for t in json.loads(p.read_text())]
    tasks = {t["task_id"]: t for t in items}
    check(len(tasks) == len(items) == 150, "Expected 150 unique tasks")
    output = {}
    retained = {}
    for model, left, right in load():
        a, b = [index(rows, rag, tasks, model) for rows, rag in [(left,False),(right,True)]]
        excluded = sorted(k for k in tasks if any("error" in x for x in a[k]["attempts"]+b[k]["attempts"]))
        keys = sorted(set(tasks) - set(excluded))
        x, y = [[d[k] for k in keys] for d in (a,b)]
        retained[model] = list(zip(x, y))
        report = dict(n=len(keys), excluded=excluded, baseline=describe(x), context_label=describe(y))
        for stage in ("first", "final"):
            def value(r):
                return r["final_functional"] if stage == "final" else r["attempts"][0]["functional_correct"]
            loss = sum(value(u) and not value(v) for u,v in zip(x,y))
            gain = sum(value(v) and not value(u) for u,v in zip(x,y))
            report[stage] = dict(loss=loss, gain=gain, exact_p=exact(loss,gain))
        output[model] = report
    def totals(pairs):
        return dict(n=len(pairs), first=[sum(pair[i]["attempts"][0]["functional_correct"]
                                             for pair in pairs) for i in (0, 1)],
                    final=[sum(pair[i]["final_functional"] for pair in pairs) for i in (0, 1)])

    full = [pair for rows in retained.values() for pair in rows]
    without_mini = [pair for m, rows in retained.items() if m != "gpt-4o-mini" for pair in rows]
    strata = {str(level): totals([p for p in full if p[0]["difficulty"] == level])
              for level in range(1, 6)}
    check(len(full) == 599 and len(without_mini) == 449, "Unexpected sample")
    return {"by_difficulty": strata, "without_mini": totals(without_mini),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(ARCHIVE.glob("*.json"))},
            "first_thresholds": [0,.5,.75,.9,1], "models": output}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
