# 0001: Python package layout and money model

## Status

Accepted

## Context

The lab grows one week at a time for 24 weeks, and each week must stay runnable and
reproducible from its tag. Week 01 introduces the first domain code: synthetic bank-style
transactions with amounts in more than one currency, loaded from CSV files that may contain
bad rows.

Money handling needs to be exact. Binary floats cannot represent values such as `0.10`
exactly, so sums drift. Imported data needs to be checked without one bad row hiding the
rest of the file.

## Decision

- Use Python 3.12 with uv for environments and a committed `uv.lock`. Shared, reusable
  code lives in `src/agentic_ai_lab/`. Each week's runnable code lives in `labs/weekNN/`
  with tests in `tests/weekNN/`. Code moves into `src/` only once a later week reuses it.
- Represent money as `decimal.Decimal` built from strings, never from `float`.
  `parse_amount` accepts only plain signed decimal text and rejects `NaN`, `Infinity`,
  exponents and thousands separators.
- Sum amounts inside a local decimal context that traps `Inexact`, `InvalidOperation` and
  `Overflow`, so a total is either exact or an error. Totals are kept per currency and
  never converted.
- Model records as frozen, slotted dataclasses that validate themselves in
  `__post_init__`. Changes produce new instances.
- Import validates per row. Invalid rows are returned as `RowError(row, field, reason)`
  values alongside the valid records. A header that does not match exactly is an error for
  the whole file. Error text never includes the rejected value.

## Consequences

- Totals such as `0.10 + 0.20` are exactly `0.30`, and scale is kept (`10.50` stays `10.50`).
- Callers must convert input to strings before parsing amounts, and must handle
  `decimal.Inexact` for totals beyond 28 significant digits.
- Records cannot be changed in place, which makes them safe to share between tasks, at the
  cost of creating new instances for every change.
- Callers of the importer must check `errors` as well as `records`. A partly bad file still
  yields its good rows, which suits reporting but means callers decide whether any error
  should stop further processing.
- The `labs/` and `src/` split keeps weekly code easy to find, but code reused later will
  need a small move into the shared package.
