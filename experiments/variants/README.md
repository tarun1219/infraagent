# Faulty-variant experiment

30 witness programs and 112 single-fault variants, run through the archived GPT-4o gate.
No model is called and nothing is deployed.

- `k8s.py`, `terraform.py`, `docker.py`: witnesses, edits and assertions
- `programs/`: the same 142 programs as files
- `run.py --check`: rebuild the corpus and check every assertion
- `run.py`: also run the gate and write `results.json` (about two minutes; needs Checkov, kubeconform, PyYAML and python-hcl2)
- `summarize.py --check`: verify hashes and `summary.json` (standard library only)

The recorded run used Checkov 3.2.529 and kubeconform 0.7.0. Digests in the `df-041` and `df-042` witnesses are placeholders.
The manuscript is in `paper/sqj/`. Run `python3 paper/sqj/check.py` to compare its numbers with the saved results.
