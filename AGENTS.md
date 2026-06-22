# Overall Best Practices

1. Avoid including redundant comments which are tautological or self-demonstating (e.g. cases where it is easily parsable what the code does at a glance so the comment does)

2. Comments should document "Why", not "What": Explain the business logic, edge-case handling, or non-obvious workarounds, rather than describing what the code syntactically does.

# Python Best Practices

1. This project uses `uv` for all Python package management. Please do the same. Prefer `uv run` vs `.venv/bin/python` for example.

2. All code must be PEP8 compliant and use type hinting. NEVER use Any type unless absolutely necessary
