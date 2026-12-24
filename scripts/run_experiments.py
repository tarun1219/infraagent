"""Generate immutable, resumable paired runs. Never execute model outputs."""
import argparse
import json
import os
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "mistral:7b-instruct-q4_K_M"
SYSTEM = ("Produce secure infrastructure code satisfying the request. "
          "Return only raw code without fences or commentary.")


def tasks():
    groups = {}
    for path in sorted((ROOT / "iachench/tasks").glob("*_tasks.json")):
        for t in json.loads(path.read_text()):
            groups.setdefault((t["language"], t["difficulty"]), []).append(t)
    if len(groups) != 15 or any(len(v) != 10 for v in groups.values()):
        raise ValueError("Expected 15 strata of ten tasks")
    for cell in groups.values():
        random.Random(42).shuffle(cell)
    return [t for batch in zip(*groups.values()) for t in batch]


def retrieve(task):
    def tokens(s):
        return set(re.findall(r"[a-z0-9]+", s.lower())) - set("a an for to the with in and of".split())
    query = tokens(task["prompt"])
    docs = []
    for p in sorted((ROOT / "rag_corpus" / task["language"]).glob("*.md")):
        snippet = p.read_text()[:1500]
        words = tokens(snippet)
        docs.append((len(query & words) / len(query | words), p.name, snippet))
    score, name, snippet = max(docs)
    return {"file": name, "score": score, "text": snippet}


def request(url, data=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def generate(provider, model, prompt, seed):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if provider == "ollama":
        result = request("http://127.0.0.1:11434/api/chat", dict(
            model=model, messages=messages, stream=False,
            options=dict(temperature=0.2, seed=seed, num_predict=2048, num_ctx=8192)))
        return result["message"]["content"], result.get("done_reason"), result["model"]
    params = dict(model=model, temperature=0.2, max_tokens=2048)
    if provider == "openai":
        result = request("https://api.openai.com/v1/chat/completions",
                         dict(params, messages=messages, seed=seed),
                         {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
        choice = result["choices"][0]
        return choice["message"]["content"], choice["finish_reason"], result["model"]
    result = request("https://api.anthropic.com/v1/messages",
                     dict(params, system=SYSTEM, messages=messages[1:]),
                     {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    return result["content"][0]["text"], result["stop_reason"], result["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["ollama", "anthropic", "openai"], default="ollama")
    parser.add_argument("--model", default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--num_tasks", type=int, choices=range(15,151,15), default=150)
    parser.add_argument("--rounds", type=int, choices=[0,1,2], default=0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    digest = None
    if args.provider == "ollama":
        models = request("http://127.0.0.1:11434/api/tags")["models"]
        digest = next(m["digest"] for m in models if m["name"] == args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    for run in range(args.runs):
        for i, task in enumerate(tasks()[:args.num_tasks]):
            for rag in ([False, True] if (run+i)%2 == 0 else [True, False]):
                doc = retrieve(task) if rag else None
                prompt = ("Reference material:\n" + doc["text"] + "\n\n" if doc else "") + task["prompt"]
                for attempt in range(args.rounds+1):
                    path = args.out / f"{task['task_id']}-{run}-{int(rag)}-{attempt}.json"
                    meta = dict(provider=args.provider, model=args.model, digest=digest, task=task,
                                run=run, rag=rag, retrieval=doc, attempt=attempt, system=SYSTEM,
                                prompt=prompt, seed=None if args.provider=="anthropic" else 42+run,
                                temperature=0.2, max_tokens=2048)
                    if path.exists():
                        row = json.loads(path.read_text())
                        if row["meta"] != meta:
                            raise ValueError(f"Run mismatch at {path}")
                    else:
                        raw, stop, resolved = generate(args.provider, args.model, prompt, 42+run)
                        if not isinstance(raw, str):
                            raise ValueError("Missing text response")
                        row = dict(meta=meta, raw=raw, stop=stop, resolved=resolved)
                        with path.open("x") as f:
                            json.dump(row, f, indent=2)
                        print(path, stop, flush=True)
                    if attempt == args.rounds:
                        break
                    from score import evaluate
                    errors = evaluate(task, row["raw"])["errors"]
                    if not errors:
                        break
                    prompt += "\nPrevious output:\n" + row["raw"] + "\nCorrect these issues: " + str(errors)


if __name__ == "__main__":
    main()
