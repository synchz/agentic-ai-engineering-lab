# Reports

Each week's results will live in `reports/weekNN/results.md`.

Every results file records:

- the exact command that was run
- the commit SHA
- the environment (OS, Python version, uv version)
- the real outcomes, as observed

Label each result along these three dimensions:

- Execution status: not run, or executed
- Data source: synthetic, mock, live, or n/a
- Execution environment: local, CI, or n/a

If a figure is an estimate rather than a measured value, mark it as estimated separately from those labels.
