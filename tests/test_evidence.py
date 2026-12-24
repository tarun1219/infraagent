import json
import sys
from pathlib import Path

import pytest

from scripts import audit, run_experiments as runner, score


def test_archive():
    assert audit.audit() == json.loads((audit.ROOT/"evidence/summary.json").read_text())
    assert audit.exact(0, 2) == .5
    assert audit.exact(0, 0) == 1


def test_duplicates():
    _, a, _ = next(audit.load())
    with pytest.raises(ValueError):
        audit.index([a[0], a[0]], False, {a[0]["task_id"]:a[0]}, "gpt-4o")


def test_contract():
    tasks = {t["task_id"]: t for t in runner.tasks()}
    assert len(tasks) == 150
    for task in tasks.values():
        assert not score.evaluate(task, "")["contract_pass"]
    valid = """apiVersion: v1
kind: ConfigMap
metadata: {name: app-config}
data: {APP_ENV: production, LOG_LEVEL: info}
"""
    assert score.evaluate(tasks["k8s-001"], valid)["contract_pass"]
    assert not score.evaluate(tasks["k8s-001"], valid.replace("production","dev"))["contract_pass"]
    tf = 'resource "aws_s3_bucket" "a" { bucket="wrong" } # my-app-artifacts-prod Environment'
    assert not score.evaluate(tasks["tf-001"], tf)["contract_pass"]
    assert not score.evaluate(tasks["df-001"], "FROM alpine\n# python:3.12-slim")["contract_pass"]


def test_runner_offline(tmp_path, monkeypatch):
    calls = []
    def fake(provider, model, prompt, seed):
        calls.append(prompt)
        return "invalid", "stop", model
    monkeypatch.setattr(runner, "generate", fake)
    monkeypatch.setattr(runner, "tasks", lambda: [task])
    monkeypatch.setitem(sys.modules, "score", score)
    task = json.loads((audit.ROOT/"iachench/tasks/df_tasks.json").read_text())[0]
    monkeypatch.setattr(sys, "argv", ["runner","--provider","openai","--model","fixture",
                                     "--out",str(tmp_path),"--rounds","1"])
    runner.main()
    runner.main()
    assert len(calls) == 4
    assert calls[0] == task["prompt"]
    assert "Correct these issues" in calls[1]
    assert calls[2].startswith("Reference material:")
    assert len(list(tmp_path.glob("*.json"))) == 4


def test_manuscript_tables():
    source = (audit.ROOT / "paper/audit.tex").read_text()
    tables = [part.split(r"\bottomrule")[0].split(r"\midrule")[1].strip().splitlines()
              for part in source.split(r"\begin{tabular}")[1:]]
    assert [len(t) for t in tables] == [8, 8]
    for i, model in enumerate(audit.audit()["models"].values()):
        for j, arm in enumerate(("baseline", "context_label")):
            cells = tables[0][2*i+j].rstrip("\\").split("&")[2:]
            assert list(map(int, cells)) == [model["n"]] + model[arm]["threshold_counts"]
        for j, stage in enumerate(("first", "final")):
            counts, changes, p = tables[1][2*i+j].rstrip("\\").split("&")[2:]
            assert counts == f"{model['baseline'][stage]}/{model['context_label'][stage]}"
            assert changes == f"{model[stage]['loss']}/{model[stage]['gain']}"
            assert float(p) == round(model[stage]["exact_p"], 3)
