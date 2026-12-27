# Reproducing the IaCBench gate audit

Use Python 3.10 or newer. From the extracted root, run

    python3 -B paper/sqj/check.py

The command checks saved measurements. It needs no network, model, cloud account, provider, key or external scanner. Treat the example programs as text. Several files deliberately violate requirements. Do not build, apply or deploy them.

## Inputs and scope

The manifest pins the input snapshot and the historical source revisions. Its SHA-256 digests cover the archived JSON, task definitions, saved programs, reference files, source excerpts and supporting scripts. It pins evidence independently of edits to the manuscript. Digests detect changes relative to this manifest and cannot authenticate the original runs.

* The three logs under `evidence/archive` contain decisions, with one rate-limit message reduced to HTTP status. The paired analysis omits both Haiku trajectories for k8s-050. The logs lack the generated files, transmitted prompts and original scanner reports.
* The 142 files under `experiments/variants/programs` have one tools and one fallback record each in `results.json`. The historical variant measurements used Python 3.9.6, Checkov 3.2.529 and kubeconform 0.7.0. Original parser package versions and the exact schema cache were not preserved. Read `run.py` and the three language catalogs to inspect construction. The offline check does not invoke them.
* The 32 identified reference files map to the baseline by filename stem. The archive includes only the historical decision projection for these files in the manifest, excluding machine paths and one generic Dockerfile record. A full checkout also verifies the original baseline JSON and its projection. The short 4o and Mini source excerpts are in `paper/source-notes`. The original 4o runner is available in the pinned repository snapshot.
* The benchmark's later development utilities are outside the study. No new evaluator, model output or independent human label enters these results.

## Checks

The checker imports the standard-library analysis functions in `scripts/audit.py`, `scripts/check_paper.py` and `experiments/variants/summarize.py`. It validates the sampled tasks, hash records, appendix phrases, threshold overlap maximum, common eligible set, sensitivity exclusions, numerical rows, switch intervals and bar coordinates. For an illustration of the predicate limits inspect tf-011, then compare k8s-011's selector with the pod label. Passing the checker establishes consistency with the saved measurements. It does not establish that every assertion represents the user's full intent.

## Checking Table 8 from archived decisions

Keep tasks whose witness passed both the tools gate and the metadata check. Compare each edit with its witness on the stored syntax flag, schema flag and score. Use the recorded decimals with no extra rounding. Within each row of Table 8, count metadata rejections and acceptances. Count distinct task identifiers separately for the 31 rejections with unchanged inputs. There are 20 such tasks. For the upper bound, subtract the 79 indistinguishable pairs from the 91 matched pairs. The remaining 12 are an upper bound, with no assumption that one rule can separate all 12. The offline checker verifies these counts.

## Inspecting a pair

Open [edits.md](edits.md) to compare each request with the changed lines and linked source files. Start with the replica count and selector in k8s-011, the ingress rule in tf-011 and the scan option in df-042. A textual difference can establish a change to an explicit field. It cannot establish a deployment outcome. To regenerate the document from saved files, use `python3 -B paper/sqj/format_edits.py` from the archive root. It prints Markdown to standard output.

## Source and reuse

Build from `paper/sqj` with `tectonic --untrusted sqj.tex`. The journal class, ORCID icon and bibliography style come from the [journal's author package](https://www.e-informatyka.pl/attach/e-Informatica_-_Downloads/AuthorGuide.zip). A new TeX installation may fetch missing packages. Compiling is optional for verification.

The project provides an Apache 2.0 notice in LICENSE. Third-party typesetting materials retain their original terms. The notice alone does not establish redistribution rights for every archived data item. The package carries no additional licence grant. The input [snapshot](https://github.com/tarun1219/infraagent/tree/c2523369fb0e4fae724378b9f3424c6dc726a6f7) is separate from this manuscript revision.
