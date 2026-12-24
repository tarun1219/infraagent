# Contributing to InfraAgent

Run `make reproduce` and `make test` before submitting changes. In issue reports include the revision, operating system, Python and tool versions, task ID and redacted traceback. Never attach keys or provider identifiers.

Treat iachench/tasks and evidence/archive as a versioned study snapshot. Place new tasks and new runs in a separate dataset with a manifest. Include task ID, language, difficulty, prompt, expected resources, validation rules, common failures and positive and negative fixtures.

Add model adapters in scripts/run_experiments.py with mocked request tests. Test both condition prompts and resume behavior. Use the provider's model identifier. Preserve raw attempts, failure status, configuration and provenance. Avoid external requests in tests.
