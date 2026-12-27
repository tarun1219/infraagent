# IaCBench and InfraAgent

**Tarun Tiwari and Amol Kandurwar**

Palo Alto Networks, Santa Clara, CA, USA

## A Faulty-Variant Audit of Infrastructure-as-Code Evaluation in IaCBench

[20-page manuscript (PDF)](paper/sqj/sqj.pdf) · [LaTeX source](paper/sqj/sqj.tex) · [Replication guide](paper/sqj/REPLICATION.md) · [Inspect all 112 edits](paper/sqj/edits.md)

The manuscript examines 112 edits across 30 Kubernetes, Terraform and Dockerfile tasks. In 31 pairs across 20 tasks, a metadata check accepted the original file and rejected the edit even though the two structural flags and security score were identical. Any deterministic rule using only those three inputs must give both files the same decision.

These are recorded decisions on constructed examples. The examples have not undergone independent human validation. The findings do not estimate how frequently generated programs violate requirements.

Verify the saved measurements offline with Python 3.10 or newer from the repository root. This command makes no model calls and runs no scanners or deployments.

```sh
python3 -B paper/sqj/check.py
```

## Earlier six-page archive analysis

[IEEE paper with authors and credentials](paper/audit.pdf) · [LaTeX source](paper/audit.tex) · [Reproduction guide](paper/REPRODUCTION.md) · [Evidence](evidence/summary.json)

This six-page retrospective self-audit examines a 150-task snapshot of IaCBench. It contains 50 Kubernetes, 50 Terraform and 50 Dockerfile prompts, each divided evenly across five difficulty levels. The separate Python benchmark in iachench/benchmark.py is an expanded historical dataset.

## Reproduce the audit without inference

Run `make reproduce` from this checkout with Python 3.10 or newer. This command uses the standard library, checks the archive and compares the regenerated summary with the checked-in JSON. It does not use model services or require credentials.

| Model | Complete pairs | First passes B / C | Final passes B / C | Final B only / C only |
|---|---:|---:|---:|---:|
| GPT-4o | 150 | 145 / 140 | 146 / 146 | 2 / 2 |
| GPT-4o-mini | 150 | 116 / 118 | 129 / 131 | 2 / 4 |
| Claude Haiku 4.5 | 149 | 139 / 133 | 147 / 149 | 0 / 2 |
| Claude Sonnet 4.5 | 150 | 145 / 145 | 148 / 150 | 0 / 2 |

B and C are baseline and context **labels**. Both allowed retries. A pass requires the archived syntax and schema flags and a score of at least 0.50. The logs do not establish task satisfaction, deployment success or comparative security. The Mini runner appears to discard the augmented prompt. One rate-limited Haiku pair is excluded. Read the [provenance notes](paper/REPRODUCTION.md) before interpreting comparisons.

## Sensitivity checks

The reversal in pass counts persists when each model is omitted in turn. Excluding Mini leaves 449 pairs. Baseline leads by 11 first-attempt passes and trails by four final passes. Across all four models, levels 1–3 account for all six additional final passes under the context label. Levels 4 and 5 tie. These are descriptive comparisons under the archived scoring rule.

## Development

Install requirements.txt in a virtual environment. Run `python -m pytest -q` for software tests. Some validator tests detect installed external binaries. Kubeconform may need network access for public schemas. Tests use a local index fixture and mocked generation.

The optional future collection runner in scripts/run_experiments.py requires explicit invocation and an output directory. Its default provider is local Ollama. OpenAI and Anthropic calls may cost money. No generation is part of the audit or CI. See `python scripts/run_experiments.py --help` for options. It saves prompts, selected documents, model IDs, raw responses and stop reasons. Use a new directory per configuration. Lexical retrieval and static contract checks differ from the historical protocol. Do not combine new outputs with these logs.

The [legacy directory](legacy/README.md) preserves earlier scripts, simulations and documentation for inspection. This draft carries no journal status claim.
