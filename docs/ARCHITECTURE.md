# Evidence flow

1. scripts/audit.py joins evidence/archive records with iachench/tasks JSON on unique task IDs. It verifies the archived decisions before removing interrupted pairs.
2. scripts/reproduce_paper.sh checks the resulting summary and archive hashes against evidence/summary.json. This path has no model or scanner dependencies.
3. paper/audit.tex describes the paired analysis. Tests check the table values against the summary.

The separate collection CLI in scripts/run_experiments.py sends paired prompts using deterministic lexical retrieval. It writes raw records independently of the archive. scripts/score.py applies partial static checks. The optional embedding backend in infraagent/rag_module.py is separate from lexical retrieval. The library validators average reporting sources for Kubernetes and Terraform so a scanner with more rules cannot dominate by count. These library scores are outside the archived decision rule.
