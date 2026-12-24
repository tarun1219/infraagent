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


def test_manuscript_tables_and_figures():
    from scripts.check_paper import direction_interval, verify
    source = (audit.ROOT / "paper/audit.tex").read_text()
    summary = json.loads((audit.ROOT / "evidence/summary.json").read_text())
    verify(source, summary)
    assert direction_interval(0, 0) is None
    assert direction_interval(2, 0) == pytest.approx((.025**.5, 1.))
    with pytest.raises(ValueError, match="single-model omissions"):
        verify(source.replace("(-4,+6)", "(-4,+5)"), summary)
    with pytest.raises(ValueError, match="Figure 1"):
        verify(source.replace("{4o B}{144}", "{4o B}{140}"), summary)
    with pytest.raises(ValueError, match="Figure 2"):
        verify(source.replace("{0.90}{+8}", "{0.90}{+7}"), summary)
    with pytest.raises(ValueError, match="Table IV"):
        verify(source.replace("113/116", "113/115"), summary)
    with pytest.raises(ValueError, match="Figure 3"):
        verify(source.replace("$+15$", "$+12$"), summary)
