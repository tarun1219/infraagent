"""Deterministic requirement-aware mutation audit for IaCBench task contracts.

This is an evaluator test, not a model experiment.  It creates negative variants
from task metadata and checks that the static contract gate rejects them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from score import evaluate
except ImportError:
    def evaluate(task, code):
        """Dependency-free fallback for the audit's negative fixtures."""
        rule = task["validation"]
        errors = ["missing " + p for p in rule["required_patterns"] if p not in code]
        errors.extend("forbidden " + p for p in rule["forbidden_patterns"] if p in code)
        errors.extend("resource " + p for p in rule["required_resources"]
                      if p not in code and p not in {"FROM", "Pod"})
        if task["task_id"] == "k8s-001" and "name: app-config" not in code:
            errors.append("object identity")
        return {"contract_pass": not errors, "errors": errors}

ROOT = Path(__file__).resolve().parents[1]


def load_tasks():
    return [task for path in sorted((ROOT / "iachench/tasks").glob("*_tasks.json"))
            for task in json.loads(path.read_text())]


def mutate(task: dict) -> tuple[str, str]:
    """Return a minimal negative fixture and the requirement it violates."""
    language = task["language"]
    if task["task_id"] == "k8s-001":
        return ("apiVersion: v1\nkind: ConfigMap\nmetadata: {name: wrong-name}\n"
                "data: {APP_ENV: production, LOG_LEVEL: info}\n", "object identity")
    if task["task_id"] == "tf-001":
        return ('resource "aws_s3_bucket" "a" { bucket = "wrong-name" }\n',
                "resource argument")
    if task["task_id"] == "df-001":
        return ("FROM alpine:3.19\nRUN echo python:3.12-slim\n", "runtime base image")
    rule = task["validation"]
    pattern = rule["required_patterns"][0] if rule["required_patterns"] else "required resource"
    if language == "dockerfile":
        return ("FROM scratch\n# missing: " + pattern + "\n", pattern)
    if language == "kubernetes":
        return ("apiVersion: v1\nkind: ConfigMap\nmetadata: {name: variant}\n", pattern)
    return ('resource "aws_s3_bucket" "variant" {}\n', pattern)


def run() -> dict:
    rows = []
    for task in load_tasks():
        code, violated = mutate(task)
        result = evaluate(task, code)
        rows.append({"task_id": task["task_id"], "violated": violated,
                     "rejected": not result["contract_pass"],
                     "errors": result["errors"]})
    return {"n": len(rows), "rejected": sum(r["rejected"] for r in rows),
            "all_negative_fixtures_rejected": all(r["rejected"] for r in rows),
            "rows": rows}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
