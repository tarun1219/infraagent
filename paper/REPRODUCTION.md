# Offline audit and provenance

Run from the repository root.

    python3 scripts/audit.py
    sh scripts/reproduce_paper.sh
    python3 scripts/build_papers.py

The last command requires Tectonic and Poppler. It builds the published audit.pdf and a local-only, Git-ignored anonymous review copy from one source. No API token, external scanner, model or third-party Python package is required for the first two commands. The shell command fails on changed hashes or results. Table I records source evidence. Tables II and III use the model order in evidence/summary.json, with threshold_counts and matched first/final comparisons respectively. Table IV uses by_difficulty. The Mini exclusion uses without_mini. Each leave-one-model-out contrast sums C minus B over the other three models at each stage. Table I can be inspected against the numbered [4o](source-notes/4o.txt) and [Mini](source-notes/mini.txt) source excerpts. They document possible code paths, not execution history. Exact p values are rounded to three decimals.

## Source ledger

* [Main revision](https://github.com/tarun1219/infraagent/tree/64cf60141eb2bbdf713402d0969b67481b479909) supplies iachench/tasks/*_tasks.json and analysis/results/llm_eval_results.json, now evidence/archive/gpt4o.json.
* [Additional revision](https://github.com/tarun1219/infraagent/tree/56925331affc61449715448dfb0f4e770eaa80f1/analysis/results) supplies mini_eval_results.json and anthropic_eval_results.json, now mini.json and anthropic.json. The HTTP 429 error body contained an organization identifier. Only its status was retained and JSON indentation normalized. Scores are unchanged.
* [Mini runner](https://github.com/tarun1219/infraagent/blob/56925331affc61449715448dfb0f4e770eaa80f1/analysis/run_mini_evaluation.py#L213-L224) constructs a local augmented prompt but calls evaluate_task with the original task. Its records cannot establish an effect of context. The exact Claude evaluator was unavailable. No record preserves sufficient evidence for independent validation of generated infrastructure.
* The four models are those listed in the main README at the audited revision. The Groq logs and older aggregates are outside this population. No simulation is an input. The paired analysis omits Haiku k8s-050 in both arms due to the C retry error. The pre-exclusion counts can be read from the two lists of final_functional flags.
* Threshold sensitivity holds first responses fixed. The archived score may mix scanners with heuristics. mean_score is a mean over records, not a fraction of secure deployments. Retry outcomes do not estimate the effect of feedback without a resampling control.

## Scope and release checks

The CLI in scripts/score.py accepts a directory of future response JSONs. It performs partial checks of resource types, API versions, literals and selected field values. It never executes generated code. Runtime validation, human adjudication and complete task-specific assertions remain open. Static checks may be sensitive to formatting. The optional future runner uses one language-filtered document ranked by token-set Jaccard similarity. The runner and updated validator scoring were not used to rewrite historical measurements.

The audit authors are Tarun Tiwari and Amol Kandurwar. The earlier benchmark preprint is by Tarun Tiwari and Radhika Gupta. Before submission, verify author approval, archive reuse rights and the venue’s current instructions. The public repository identifies the project.

## Figures and derived counts

The paper uses only evidence/summary.json and source inspection. Figure 1 sums threshold_losses across the three languages within each model and arm. Figure 2 subtracts the baseline first-attempt counts from the 4o context counts at each cutoff. Figure 3 uses the four model-level first and final counts, summed by arm. The difference C minus B changes from 536 − 545 to 576 − 570. The middle bar is the difference between these two values. The 22 structural failures among perfect Claude Terraform scores are 200 minus the four Terraform first-pass counts (44, 42, 46, 46). These summaries count repeated tasks across models and arms. They are descriptive totals.

Both six-page PDFs use the IEEEtran two-column layout. The TeX build uses Times New Roman when installed, otherwise TeX Gyre Termes. Verify pagination after any author or font changes. This six-page retrospective self-audit reuses the existing observations from the [earlier benchmark preprint](https://doi.org/10.2139/ssrn.6829506). The paired sensitivity analysis, source audit and reporting recommendations are the focus of this paper. The two manuscripts should be disclosed together to editors when applicable. This document makes no acceptance claim.

Run `python3 scripts/check_paper.py` to check the three numerical tables and figure values directly against the saved summary. This command runs no generation or benchmark evaluation. Table III reports percentage-point differences over all retained pairs. Its confidence intervals use a different denominator, the number of discordant pairs. The checker inverts the exact binomial tails for the share of those pairs favoring C. With no discordance this share is undefined. The intervals assume independent switches and are unadjusted for multiple comparisons.

Run `python3 scripts/variant_audit.py` for the deterministic requirement-aware control. It creates one negative fixture for each of the 150 task contracts and verifies rejection. This is a local evaluator test. It does not rerun a model, use an API, or validate the historical generated programs.
