"""Static task-contract checks for future generations. No deployment or execution."""
import json
import re
import sys
from pathlib import Path

import hcl2
import yaml
from lark.exceptions import LarkError


def evaluate(task, raw):
    code = re.sub(r"^\s*```[^\n]*\n|\n```\s*$", "", raw)
    rules = task["validation"]
    errors = []
    language = task["language"]
    try:
        if language == "kubernetes":
            docs = [d for d in yaml.safe_load_all(code) if d is not None]
            resources = set()
            for d in docs:
                if not isinstance(d, dict) or not isinstance(d.get("kind"), str):
                    raise ValueError("Expected Kubernetes objects")
                kind = d["kind"]
                resources.add(kind)
                version = rules["required_api_versions"].get(kind)
                if not d.get("apiVersion") or (version and d["apiVersion"] != version):
                    errors.append("API version for " + kind)
                meta = d.get("metadata") or {}
                if not isinstance(meta, dict) or not meta.get("name"):
                    errors.append("Missing metadata.name for " + kind)
                if kind == "Deployment":
                    spec = d.get("spec", {})
                    labels = spec.get("template", {}).get("metadata", {}).get("labels", {})
                    selector = spec.get("selector", {}).get("matchLabels", {})
                    if not selector or any(labels.get(k) != v for k,v in selector.items()):
                        errors.append("Deployment selector and template labels")
                if task["task_id"] == "k8s-001" and kind == "ConfigMap":
                    if (meta.get("name") != "app-config" or meta.get("namespace","default") != "default"
                            or d.get("data") != {"APP_ENV":"production", "LOG_LEVEL":"info"}):
                        errors.append("ConfigMap identity or data")
            text = yaml.safe_dump_all(docs, sort_keys=False)
        elif language == "terraform":
            blocks = hcl2.loads(code).get("resource", [])
            resources = {k.strip('"') for b in blocks for k in b}
            if task["task_id"] == "tf-001":
                names = [obj.get("bucket") for b in blocks for k, instances in b.items()
                         if k.strip('"') == "aws_s3_bucket" for obj in instances.values()]
                if not any(str(v[0] if isinstance(v,list) else v).strip('"') == "my-app-artifacts-prod"
                           for v in names):
                    errors.append("Bucket identity")
            text = re.sub(r"(?m)^\s*(?:#|//).*?$|/\*[\s\S]*?\*/", "", code)
        elif language == "dockerfile":
            text = "\n".join(line.strip() for line in code.replace("\\\n", " ").splitlines()
                             if line.strip() and not line.lstrip().startswith("#"))
            instructions = [line.split(maxsplit=1) for line in text.splitlines()]
            resources = {line[0].upper() for line in instructions if len(line)==2}
            if any(len(line)!=2 for line in instructions) or "FROM" not in resources:
                errors.append("Missing instruction argument or base image")
            if task["task_id"] == "df-001" and not re.search(r"(?im)^FROM python:3\.12-slim(?:\s|$)", text):
                errors.append("Python base image")
        else:
            raise ValueError("Unknown language")
        expected = set(task["expected_resources"]) | set(rules["required_resources"])
        errors.extend("Missing resource " + r for r in sorted(expected - resources))
        for p in rules["required_patterns"]:
            if p not in text:
                errors.append("Missing literal " + p)
        for p in rules["forbidden_patterns"]:
            if p in text:
                errors.append("Forbidden literal " + p)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, yaml.YAMLError, LarkError) as exc:
        errors.append("Parse or structure error: " + type(exc).__name__)
    return {"contract_pass": not errors, "errors":errors, "runtime_verified":False}


if __name__ == "__main__":
    for path in sorted(Path(sys.argv[1]).glob("*.json")):
        row = json.loads(path.read_text())
        print(json.dumps({"file":path.name, **evaluate(row["meta"]["task"], row["raw"])}))
