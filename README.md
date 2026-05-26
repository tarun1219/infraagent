# IaCBench: How Reliably Do Large Language Models Generate Secure Infrastructure-as-Code?

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://github.com/tarun1219/infraagent/workflows/Tests/badge.svg)](https://github.com/tarun1219/infraagent/actions)
[![Paper](https://img.shields.io/badge/Paper-SSRN%20Preprint-brightgreen.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6829506)

**Paper:** *"IaCBench: How Reliably Do Large Language Models Generate Secure Infrastructure-as-Code? A Multi-Language Benchmark and Empirical Study of Frontier Models"*

> Under review at **The Journal of Systems & Software**

## Key Findings

- Frontier models achieve **86–99% functional correctness** but security compliance remains uneven
- **Claude models: 94–97% security** vs. **GPT models: ~84% security** — a persistent ~10 pp gap
- **Terraform IAM** is the hardest security domain (GPT ≈65%, Claude ≈100%)
- RAG acts as a **tail-risk reducer**, pushing Claude Sonnet 4.5 to **100% functional correctness**
- A mandatory security prompt improves GPT security by **+4–5 pp**, but a residual gap remains

## What's Included

| Component | Description |
|-----------|-------------|
| **IaCBench** | 150 curated IaC tasks (Kubernetes, Terraform, Dockerfile × L1–L5 difficulty) |
| **InfraAgent** | Evaluation harness: RAG + four-layer validation + iterative self-correction |
| **Validation Policies** | 47 OPA/Rego policies, Checkov CIS checks, Hadolint rules |
| **Reference Solutions** | Expert-reviewed solutions for all 150 tasks |
| **Scripts** | Reproduce all paper figures and statistical tables |
| **Results** | Per-task results for 4 frontier models × 2 conditions |

## Results Summary

### Functional Correctness (%, with up to 2 self-correction rounds)

| Model | Baseline | RAG+SC |
|-------|----------|--------|
| GPT-4o | 97.3 | 97.3 |
| GPT-4o-mini | 86.0 | 87.3 |
| Claude Haiku 4.5 | 98.0 | 99.3 |
| **Claude Sonnet 4.5** | **98.7** | **100.0** |

### Security Pass Rate (%)

| Model | Baseline | RAG+SC |
|-------|----------|--------|
| GPT-4o | 84.1 | 84.9 |
| GPT-4o-mini | 84.0 | 84.6 |
| Claude Haiku 4.5 | 94.3 | 96.2 |
| Claude Sonnet 4.5 | 96.5 | 96.5 |

### Per-Language Functional Correctness (%, Baseline)

| Model | Kubernetes | Terraform | Dockerfile |
|-------|------------|-----------|------------|
| GPT-4o | 96 | 96 | 100 |
| GPT-4o-mini | 70 | 88 | 100 |
| Claude Haiku 4.5 | 96 | 98 | 100 |
| Claude Sonnet 4.5 | 100 | 98 | 98 |

## Four-Layer Validation Pipeline

| Layer | Name | Tool | Criterion |
|-------|------|------|-----------|
| 1 | Syntax | yamllint / hcl2 / dockerfile-parse | No parse errors |
| 2 | Schema | kubeconform / terraform validate / hadolint | API-conformant |
| 3 | Security | OPA/Rego / Checkov / Hadolint | No critical violations |
| 4 | Functional | Structural diffing + semantic checks | Meets task spec |

## Quick Start

```bash
git clone https://github.com/tarun1219/infraagent.git
cd infraagent
pip install -r requirements.txt

# Run 10 sample tasks with Claude Sonnet
python scripts/run_experiments.py --condition rag+sc --model claude-sonnet --num_tasks 10

# Run baseline (no RAG) with GPT-4o
python scripts/run_experiments.py --condition baseline --model gpt-4o --num_tasks 10

# Reproduce all paper figures
python scripts/plot_figures.py --output paper_figures/
```

## System Requirements

- Python 3.10+
- API keys for OpenAI and/or Anthropic (set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`)
- Docker + kind (optional, for Kubernetes server-side dry-run validation)
- LocalStack (optional, for Terraform deployment testing)

## Documentation

- 📖 [Installation](docs/INSTALL.md)
- 🚀 [5-Minute Quickstart](docs/QUICKSTART.md)
- 📊 [Reproduce Paper Results](docs/PAPER.md)
- 🏗️ [Architecture](docs/ARCHITECTURE.md)
- ❓ [FAQ](docs/FAQ.md)

## Failure Mode Taxonomy

```
Error Class            | % of GPT-4o-mini Failures | SC Recovery Rate
-----------------------|---------------------------|------------------
Security Misconfig     |           58%             |     Low
Schema Errors          |           28%             |     Moderate
Semantic Errors        |           14%             |     Moderate
```

Security misconfigurations dominate GPT-4o-mini failures and are the hardest to repair
via self-correction — the model must understand and apply security policy rules, not
merely fix structural mistakes. This is why RAG (which provides security documentation
upfront) and mandatory security prompts are more effective than iterative repair alone.

## Citation

```bibtex
@article{tiwari2026iacbench,
  title   = {IaCBench: How Reliably Do Large Language Models Generate Secure
             Infrastructure-as-Code? A Multi-Language Benchmark and Empirical
             Study of Frontier Models},
  author  = {Tiwari, Tarun and Gupta, Radhika},
  year    = {2026},
  journal = {Available at SSRN},
  doi     = {10.2139/ssrn.6829506},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6829506},
  note    = {Under review at The Journal of Systems \& Software}
}
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
