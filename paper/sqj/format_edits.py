"""Format existing requests and file differences without executing configurations."""
from pathlib import Path
from difflib import unified_diff
import json
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "experiments/variants"


def content(record):
    folder = DATA / "programs" / record["task"]
    path, = folder.glob(record["kind"].lower() + ".*")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(path)
    return str(path.relative_to(ROOT)), raw.decode().splitlines()


def render():
    prompts = {row["task_id"]: row["prompt"]
               for f in sorted((ROOT / "iachench/tasks").glob("*_tasks.json"))
               for row in json.loads(f.read_text())}
    records = json.loads((DATA / "results.json").read_text())["programs"]
    lines = ["# Inspecting the 112 recorded edits", "",
             "Read the request before interpreting each change. Minus lines belong to the witness and plus lines to the edit. The quoted fragment identifies the intended requirement. The original authors supplied the targets. This comparison cannot certify compliance, build success or runtime behaviour. Treat all files as text.", ""]
    for w in records:
        if w["kind"] != "WITNESS":
            continue
        task = w["task"]
        name, original = content(w)
        lines.extend(["## " + task, "", "~~~~text", prompts[task], "~~~~", "",
                      "[Full witness](../../" + name + ")", ""])
        for v in records:
            if v["task"] != task or v["kind"] == "WITNESS":
                continue
            other, changed = content(v)
            diff = list(unified_diff(original, changed, name, other, n=3, lineterm=""))
            if not diff or v["phrase"] not in prompts[task]:
                raise ValueError(other)
            lines.extend(["### " + task + " " + v["kind"], "",
                          "Target fragment “" + v["phrase"] + "”", "",
                          "[Full edited file](../../" + other + ")", "",
                          "~~~~diff", *diff, "~~~~", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(), end="")
