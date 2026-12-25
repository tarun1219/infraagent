#!/usr/bin/env python3
"""Run witnesses and faulty variants through the archived GPT-4o gate.

The gate is imported unchanged from legacy/analysis/run_llm_evaluation.py.
It runs in two configurations:
  tools     Checkov and kubeconform available
  fallback  neither available, so the runner's own fallbacks decide
No model is called and no generated program is executed or deployed.
"""
import argparse, collections, concurrent.futures as cf, hashlib, importlib.util, json, re, subprocess, sys
from pathlib import Path
import hcl2, yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import docker, k8s, terraform  # noqa: E402

def load_gate(fallback):
    spec = importlib.util.spec_from_file_location("gate", ROOT / "legacy/analysis/run_llm_evaluation.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if fallback:  # the results the runner produces when the executables are missing
        m.run_checkov = lambda p: {"passed": 0, "failed": 0, "score": 0.0}
        m.run_kubeconform = m._yaml_parse_valid
    return m.validate_code

# ---- parsed views used by the task assertions ----
class K8s:
    def __init__(self, text): self.docs = [d for d in yaml.safe_load_all(text) if d]
    def kind(self, k): return [d for d in self.docs if d["kind"] == k]
    def has(self, k, n): return any(d["metadata"]["name"] == n for d in self.kind(k))
    @staticmethod
    def path(d, p):
        for s in p.split("."):
            if isinstance(d, list): d = d[int(s)] if int(s) < len(d) else None
            elif isinstance(d, dict): d = d.get(s)
            else: return None
        return d
    def get(self, k, p): return [self.path(d, p) for d in self.kind(k)]
    def ctrs(self, k): return [c for d in self.kind(k) for c in d["spec"]["template"]["spec"]["containers"]]
    def images(self, k): return [c["image"] for c in self.ctrs(k)]
    def ctx(self, k, f): return [c.get("securityContext", {}).get(f) for c in self.ctrs(k)]
    def selects(self, sel, work, p="spec.selector"):
        """The first selector object matches the pod labels of the first workload."""
        if not self.kind(sel) or not self.kind(work): return False
        s = self.get(sel, p)[0] or {}; l = self.get(work, "spec.template.metadata.labels")[0]
        return bool(s) and all(l.get(k) == v for k, v in s.items())

def norm(v):
    if isinstance(v, dict): return {norm(k): norm(x) for k, x in v.items() if not str(k).startswith("__")}
    if isinstance(v, list): return [norm(x) for x in v]
    if isinstance(v, str) and len(v) > 1 and v[0] == v[-1] == '"': return v[1:-1]
    return v

class Tf:
    def __init__(self, text): self.tree = norm(hcl2.loads(text))
    def res(self, t): return {n: b for r in self.tree.get("resource", []) for n, b in r.get(t, {}).items()}
    def attr(self, t, a):
        out = []
        for b in self.res(t).values():
            v = b.get(a)
            out.append(v[0] if isinstance(v, list) and len(v) == 1 else v)
        return out
    def js(self, t, n=None):
        def flat(v):  # python-hcl2 wraps single values in lists
            if isinstance(v, dict): return {k: flat(x) for k, x in v.items()}
            if isinstance(v, list): return flat(v[0]) if len(v) == 1 else [flat(x) for x in v]
            return v
        r = self.res(t); return json.dumps(flat(r.get(n, {}) if n else r)).replace("'", '"')
    def region(self):
        r = self.tree["provider"][0]["aws"]["region"]; return r[0] if isinstance(r, list) else r

class Docker:
    def __init__(self, text):
        self.text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        self.stages = []
        for line in self.text.replace("\\\n", " ").splitlines():
            if not line.strip(): continue
            op, _, arg = line.strip().partition(" "); op = op.upper(); arg = arg.strip()
            if op == "FROM": self.stages.append({"base": arg.split()[0], "ops": []})
            elif self.stages: self.stages[-1]["ops"].append((op, arg))
    def base(self): return self.stages[-1]["base"]
    def last(self, op): return [a for o, a in self.stages[-1]["ops"] if o == op][-1:]
    def any(self, op, s, stage=None):
        st = self.stages if stage is None else [self.stages[stage]]
        return any(o == op and s in a for x in st for o, a in x["ops"])
    def before(self, a, b):
        args = [x[1] for x in self.stages[-1]["ops"]]
        i = [n for n, x in enumerate(args) if a in x]; j = [n for n, x in enumerate(args) if x == b]
        return bool(i and j and i[0] < j[0])

VIEW = {"kubernetes": K8s, "terraform": Tf, "dockerfile": Docker}
EXT = {"kubernetes": "yaml", "terraform": "tf", "dockerfile": "dockerfile"}

def metadata_ok(task, text):
    """Only the checks the benchmark ships in each task's own validation block."""
    v, lang = task["validation"], task["language"]
    bare = re.sub(r"(?m)^\s*(?:#|//).*$", "", text)
    try:
        if lang == "kubernetes":
            docs = K8s(text).docs; kinds = {d["kind"]: d["apiVersion"] for d in docs}
            ok = all(k in kinds for k in v["required_resources"]) and all(kinds.get(k, a) == a for k, a in v["required_api_versions"].items())
        elif lang == "terraform": ok = all(Tf(text).res(r) for r in v["required_resources"])
        else: ok = bool(Docker(text).stages)
    except Exception: return False
    return ok and all(p in bare for p in v["required_patterns"]) and not any(p in bare for p in v["forbidden_patterns"])

def tasks():
    out = {}
    for f in ("k8s", "tf", "df"):
        d = json.loads((ROOT / f"iachench/tasks/{f}_tasks.json").read_text())
        out.update({t["task_id"]: t for t in (d["tasks"] if isinstance(d, dict) else d)})
    return out

def sample(ts):
    n = collections.Counter(); keep = []
    for i, t in ts.items():
        k = (t["language"], t["difficulty"]); n[k] += 1
        if n[k] <= 2: keep.append(i)
    return keep

def build(ts):
    cat = {**k8s.T, **terraform.T, **docker.T}
    assert set(cat) == set(sample(ts)), "catalog must equal the fixed sample"
    rows, bad = [], []
    def need(ok, msg):
        if not ok: bad.append(msg)
    for i in sample(ts):
        t = ts[i]; text, faults = cat[i]; view = VIEW[t["language"]]
        base = {"task": i, "language": t["language"], "level": t["difficulty"]}
        w = view(text)
        for c, *_r, chk in faults: need(chk(w), f"{i} {c}: assertion rejects the witness")
        rows.append({**base, "kind": "WITNESS", "text": text})
        for c, phrase, old, new, chk in faults:
            need(phrase in t["prompt"], f"{i} {c}: phrase not in prompt: {phrase}")
            need(text.count(old) == 1, f"{i} {c}: edit matches {text.count(old)} places")
            m = text.replace(old, new)
            need(not chk(view(m)), f"{i} {c}: assertion accepts the variant")
            rows.append({**base, "kind": c, "phrase": phrase, "text": m})
    if bad: sys.exit("\n".join(bad))
    return rows

def reference_rows(ts):
    out = []
    for p in sorted((ROOT / "reference_solutions").rglob("*")):
        m = re.match(r"((?:k8s|tf|df)-\d{3})-", p.name)
        if not m: continue
        t = ts[m[1]]; text = p.read_text(); req = t["validation"]["required_resources"]
        if t["language"] == "kubernetes": miss = [r for r in req if not K8s(text).kind(r)]
        elif t["language"] == "terraform": miss = [r for r in req if not Tf(text).res(r)]
        else: miss = []
        out.append({"task": m[1], "file": p.name, "language": t["language"], "missing_required_resources": miss, "text": text})
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true", help="build and check assertions only")
    a = ap.parse_args(); ts = tasks(); rows = build(ts); refs = reference_rows(ts)
    print(len(rows), "programs,", sum(r["kind"] != "WITNESS" for r in rows), "variants")
    if a.check: return
    gates = {"tools": load_gate(False), "fallback": load_gate(True)}
    def go(r):
        r = dict(r); text = r.pop("text"); r["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        r["gate"] = {}
        for g, f in gates.items():
            v = f(text, r["language"])
            r["gate"][g] = {"syntax": v["syntax_valid"], "schema": v["schema_valid"], "score": v["security_score"],
                            "passed": v["checkov_passed"], "failed": v["checkov_failed"], "accept": v["functional_correct"]}
        r["metadata"] = metadata_ok(ts[r["task"]], text)
        return r
    out = HERE / "programs"
    for r in rows:
        d = out / r["task"]; d.mkdir(parents=True, exist_ok=True)
        (d / f"{r['kind'].lower()}.{EXT[r['language']]}").write_text(r["text"])
    with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(go, rows)); rr = list(ex.map(go, refs))
    ver = lambda c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    meta = {"checkov": ver(["checkov", "--version"]), "kubeconform": ver(["kubeconform", "-v"]), "python": sys.version.split()[0]}
    (HERE / "results.json").write_text(json.dumps({"meta": meta, "programs": res, "references": rr}, indent=1) + "\n")

if __name__ == "__main__": main()
