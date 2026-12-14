# Week 01: typed Python transaction lab

This week builds a small, fully typed Python package that reads bank-style transactions from
a CSV file, validates every row, adds up the money exactly, and runs a simulated async lookup
with timeouts and clean cancellation. These are the foundations later weeks build on.

All data is synthetic. Nothing in this week touches the network: the "merchant lookup" is an
in-memory fake that only pretends to be slow.

This guide is written for complete beginners and fresh graduates. No prior programming
experience is assumed. Every term is explained in plain words when it first appears, and the
most common ones are collected in [Key words](#key-words) below. You can follow every step by
copying the commands exactly as written.

If you already know Kotlin or Java, some sections add short comparisons with those languages.
They are optional asides: you can skip every one of them and still follow the whole guide.

## Contents

1. [Key words](#key-words)
2. [What you will learn](#what-you-will-learn)
3. [Prerequisites](#prerequisites)
4. [Setup from a fresh clone](#setup-from-a-fresh-clone)
5. [Expected output](#expected-output)
6. [How the code fits together](#how-the-code-fits-together)
7. [File by file walkthrough](#file-by-file-walkthrough)
8. [Design notes](#design-notes)
9. [Money as Decimal: Kotlin and Python](#money-as-decimal-kotlin-and-python)
10. [Common errors and fixes](#common-errors-and-fixes)
11. [What to try next](#what-to-try-next)

## Key words

- **Terminal** (or command line): a window where you type commands instead of clicking. Each
  grey box of commands in this guide is meant to be typed or pasted there.
- **Repository**: the project folder, tracked by **git**, a tool that records every change.
  A **branch** is a named line of changes that can keep growing. A **tag** is a fixed label
  on one commit that never moves; this lab uses tags such as `week-01` to mark each finished
  week.
- **Python**: the programming language used in this lab. A **module** is one `.py` file and a
  **package** is a folder of modules.
- **Function**: a named block of code that takes inputs and returns a result.
- **Class**: a template for creating objects that hold data together, such as one
  transaction with its date, amount and currency.
- **Type hint**: a note in the code such as `amount: Decimal` that says what kind of value
  a variable should hold.
- **CSV**: a plain text table where each line is a row and commas separate the columns.
- **Validation**: checking that data follows the rules (a real date, a valid amount) before
  using it.
- **Test**: a small piece of code that runs the real code and checks the answer. **pytest**
  runs all of them.
- **Linter**: a tool that reads code and points out mistakes and style problems. This lab
  uses **Ruff**.

## What you will learn

Each item points to the place in the code where you can see it. A sentence that starts with
"If you know Kotlin" is an optional aside; skip it if Kotlin means nothing to you.

- **Dataclasses.** A dataclass is a class whose main job is to hold data. `Transaction` in
  `models.py` is a `@dataclass(frozen=True, slots=True, kw_only=True)`: equality checks and
  a readable printed form (its `repr`) come for free, and `frozen=True` means fields cannot be
  changed after creation. `__post_init__` runs validation every time an instance is built.
  If you know Kotlin: it is close to a `data class` with only `val` properties.
- **Typing.** Every function has type hints. You will see `str | None` (a text value or
  nothing at all), `TypedDict` for a dictionary with known keys (`RawTransaction`), `Protocol`
  for interfaces defined by the methods an object has (`TransactionValidator`,
  `MerchantLookup`) and `StrEnum` for a fixed set of named text values (`FetchOutcome`).
  Python does not enforce hints at run time, so the code also validates values explicitly.
  If you know Kotlin: `str | None` is like `String?`.
- **Decimal.** Money is `decimal.Decimal` built from strings, never `float`. A `float` stores
  numbers in binary and cannot hold values such as `0.1` exactly; `Decimal` can.
  `sum_by_currency` adds amounts under a strict decimal context so a total that would need
  rounding raises an error instead of quietly losing a digit.
- **csv.** `csv_import.py` uses `csv.DictReader` with a strict header check (the header is the
  first line, naming the columns) and reports bad rows one by one instead of failing on the
  first problem.
- **asyncio.** Async code can wait for several slow operations at the same time instead of
  one after another. `async_fetch.py` uses `asyncio.timeout` for a per-call deadline,
  `asyncio.TaskGroup` to run several lookups together and make sure none is left running
  afterwards, and lets `asyncio.CancelledError` (the signal that a task was stopped)
  propagate. If you know Kotlin: these are similar to `withTimeout`, `coroutineScope` and not
  swallowing `CancellationException`.
- **pytest.** The tests in `tests/week01/` are plain functions with `assert`, use
  `@pytest.mark.parametrize` for tables of bad inputs, `tmp_path` for throwaway CSV files and
  `capsys` to capture the demo output.

## Prerequisites

You need three things:

- **git**, to clone the repository.
- **uv**, the Python project manager used by this lab. It creates the virtual environment,
  installs the exact locked dependencies and runs commands inside that environment. If you
  know Gradle, think of `uv.lock` as a dependency lock file and `uv run` as "run this inside
  the project's environment". Install it by following
  <https://docs.astral.sh/uv/getting-started/installation/>.
- **Python 3.12**. You do not have to install it yourself. The repository has a
  `.python-version` file that says `3.12`, and `uv sync` downloads a matching Python if your
  machine does not have one.

Check that git and uv are available:

```bash
git --version
uv --version
```

## Setup from a fresh clone

Run these commands one at a time. Every command after `cd` must be run from the repository
root, the folder that contains `pyproject.toml`.

```bash
# 1. Get the code and check out the Week 01 tag
git clone https://github.com/synchz/agentic-ai-engineering-lab.git
cd agentic-ai-engineering-lab
git checkout week-01

# 2. Create .venv and install the exact versions from uv.lock
uv sync --locked

# 3. Run the demo
uv run python -m labs.week01.demo

# 4. Run the Week 01 tests
uv run pytest -q tests/week01

# 5. Lint and format checks
uv run ruff check .
uv run ruff format --check .
```

What each step does:

- `git checkout week-01` checks out the `week-01` tag, a fixed snapshot of the code as it was
  when Week 01 was finished. Git prints a note starting with `Note: switching to 'week-01'.`
  and says you are in "detached HEAD" state. That note is expected and harmless when you only
  want to read and run the code.
- `uv sync --locked` creates a `.venv` folder in the repository and installs pytest and Ruff
  into it. `--locked` means "use `uv.lock` exactly and fail if it is out of date", so everyone
  gets the same versions.
- `uv run ...` runs the command inside `.venv`. You never need to activate the environment by
  hand.
- `python -m labs.week01.demo` runs the demo as a module. This is important: it makes Python
  treat the current folder as the import root, so `from labs.week01.models import ...` works.
- `ruff check .` is the linter. `ruff format --check .` only reports files that would be
  reformatted; it does not change anything.

## Expected output

The blocks below are real output from the commands above. Version numbers and timings (for
example `in 265ms` or `0.49s`) will differ on your machine.

`uv sync --locked` on a fresh clone:

```text
Using CPython 3.12.16
Creating virtual environment at: .venv
Resolved 8 packages in 0.79ms
   Building agentic-ai-engineering-lab @ file:///path/to/agentic-ai-engineering-lab
      Built agentic-ai-engineering-lab @ file:///path/to/agentic-ai-engineering-lab
Prepared 1 package in 265ms
warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.
         If the cache and target directories are on different filesystems, hardlinking may not be supported.
         If this is intentional, set `export UV_LINK_MODE=copy` or use `--link-mode=copy` to suppress this warning.
Installed 7 packages in 76ms
 + agentic-ai-engineering-lab==0.0.0 (from file:///path/to/agentic-ai-engineering-lab)
 + iniconfig==2.3.1
 + packaging==26.4
 + pluggy==1.7.0
 + pygments==2.21.0
 + pytest==9.2.0
 + ruff==0.17.6
```

In this guide, `/path/to/` stands for the folder on your machine; your output shows the
real location where you cloned the repository. The hardlink warning only
appears when the uv cache and the project are on different filesystems. It is harmless.

`uv run python -m labs.week01.demo`:

```text
Week 01 transaction lab demo (synthetic data)
Loaded 7 records from fixtures/synthetic/transactions.csv
Rejected 5 rows:
  row 7: transaction_id: duplicate of row 3, first occurrence kept
  row 8: amount: must be a plain decimal number with an optional sign
  row 9: posted_date: is not a real calendar date
  row 10: transaction_id: must not be blank
  row 11: amount: must be a plain decimal number with an optional sign
Totals by currency:
  EUR 0.30
  GBP 2397.85
Merchant lookup (timeout 0.1s):
  Corner Grocer: found (groceries, GB)
  Sample Books: timed_out
Active lookups after run: 0
```

How to read it: 12 rows go in, 7 are accepted and 5 are rejected with a row number, a field
and a reason. The EUR total is exactly `0.30`. `Sample Books` times out on purpose because
its fake delay (0.5 s) is longer than the timeout (0.1 s). The last line shows that no lookup
was left running.

`uv run pytest -q tests/week01` (each dot is one passing test):

```text
........................................................................ [ 40%]
........................................................................ [ 81%]
................................                                         [100%]
176 passed in 0.43s
```

This count is for the `week-01` tag. On the current `main` branch the same command reports
181 passed, because later weeks add tests.

`uv run ruff check .`:

```text
All checks passed!
```

`uv run ruff format --check .`:

```text
24 files already formatted
```

The file count in the last line covers the whole repository, so it can change as later
weeks add files. On the `week-01` tag it is 24; on the current `main` branch it is 48.

## How the code fits together

```text
fixtures/synthetic/transactions.csv
        |
        v
csv_import.load_transactions      strict header check, then row by row:
        |                         date.fromisoformat, parse_amount, Transaction(...)
        |                         duplicate ids rejected, first occurrence kept
        v
ImportResult(records, errors)     valid rows and RowError(row, field, reason)
        |
        v
models.sum_by_currency            exact Decimal totals, one per currency
        |
        v
demo output                       counts, errors by row, totals, merchant lookups
```

The merchant lookup in `async_fetch.py` is a separate small piece. The demo calls it at the
end to show timeouts and cleanup.

## File by file walkthrough

### Files in `labs/week01/`

| File | Main contents |
| ---- | ------------- |
| `__init__.py` | Marks the folder as a Python package |
| `models.py` | `Transaction`, `parse_amount`, `validate_transaction`, `sum_by_currency` |
| `csv_import.py` | `load_transactions(path)` returning an `ImportResult` |
| `async_fetch.py` | `FakeMerchantDirectory`, `fetch_merchant`, `fetch_all` |
| `demo.py` | Runs the whole flow on the synthetic fixture |
| `README.md` | This guide |

**`__init__.py`** contains only a one-line docstring. Its job is to make `labs/week01` a
regular package, so that `import labs.week01.models` and `python -m labs.week01.demo` work.
The parent folder `labs/` has its own `__init__.py` for the same reason. (If you know Kotlin:
this is roughly what a package declaration gives you, except that Python decides it from
folders.)

**`models.py`** is the domain model. It defines:

- `TransactionValidationError`, a `ValueError` subclass that carries a `field` and a `reason`.
  Its message never includes the rejected value, so bad data does not leak into logs.
- `RawTransaction`, a `TypedDict` describing an unparsed record where every value is a string.
- `Transaction`, the frozen dataclass. Building one calls `validate_transaction`, so an invalid
  `Transaction` cannot exist.
- `parse_amount`, which accepts only plain decimal text such as `10.50` or `-3`.
- `validate_transaction`, which checks each field in order and raises on the first bad one.
- `TransactionValidator` (a `Protocol`) and `DefaultTransactionValidator`, which show how to
  describe an interface without inheritance.
- `sum_by_currency`, which returns one exact total per currency.

**`csv_import.py`** turns a CSV file into records. It checks that the header matches
`EXPECTED_HEADER` exactly, then parses each data row on its own. A bad row becomes a `RowError`
and the loop continues, so one broken line never hides the rest of the file. A bad header,
an empty file, invalid UTF-8 or broken CSV quoting raise `CsvImportError` for the whole file.
`ImportResult` holds both lists as tuples, so the result cannot be changed afterwards.

**`async_fetch.py`** simulates looking up merchant details. `FakeMerchantDirectory` answers
from a dictionary after a configurable delay and counts how many lookups are active.
`fetch_merchant` wraps one lookup in `asyncio.timeout` and reports `found`, `not_found` or
`timed_out`. `fetch_all` runs many lookups at once inside an `asyncio.TaskGroup` and returns
the results in input order. The `finally` block in `lookup` is what brings the active count
back to zero after success, timeout or cancellation.

**`demo.py`** wires everything together. It loads the fixture, prints accepted and rejected
counts, prints totals, then runs two lookups: one fast and one deliberately slow. It never
prints account ids. The `if __name__ == "__main__":` block at the bottom is Python's version
of a `main` function: it runs only when the file is executed, not when it is imported (the
tests import it and call `main()` directly).

### The fixture: `fixtures/synthetic/transactions.csv`

Twelve hand-written rows. Each row exists to exercise one rule: a salary credit, ordinary
debits, a refund that cancels a debit, two EUR amounts that must add up to exactly `0.30`, a
duplicate id, a malformed amount `1,250.00`, an impossible date `2026-02-30`, a missing id
and an amount of `NaN`. The full row table is in
[fixtures/synthetic/README.md](../../fixtures/synthetic/README.md).

### The tests: `tests/week01/`

| File | What it checks |
| ---- | -------------- |
| `test_models.py` | Parsing, validation rules, exact sums, immutability, error messages |
| `test_csv_import.py` | The fixture result, bad headers, short and long rows, duplicates, encodings |
| `test_async_fetch.py` | Found, not found, timeout, concurrency, cancellation and cleanup |
| `test_demo.py` | The demo output, that no account id is printed, and that it runs quickly |

The tests can import `labs.week01` because `pyproject.toml` sets `pythonpath = ["."]` for
pytest. The async tests drive the code with `asyncio.run(...)`, so no extra pytest plugin is
needed.

## Design notes

- Amounts are signed. Positive is a credit (including refunds), negative is a debit.
- Money is `Decimal` built from strings. `parse_amount` accepts only plain decimal text,
  so `NaN`, `Infinity`, exponents and thousands separators are rejected.
- Totals are summed under an exact decimal context. A result that would need rounding
  raises `decimal.Inexact` instead of silently losing a digit.
- Currencies are never combined or converted.
- Errors carry the row, the field and a reason, never the rejected value. Account ids are
  not printed by the demo.
- A bad header rejects the whole file. Bad rows are reported and the rest are still loaded.
- `fetch_all` uses `asyncio.TaskGroup`, so no task outlives the call. Each lookup has its own
  `asyncio.timeout`. Cancelling the caller cancels every lookup and cleanup still runs.

The reasoning behind the package layout and the money model is recorded in
[ADR 0001](../../docs/adr/0001-python-package-and-money-model.md).

## Money as Decimal: Kotlin and Python

This section is an optional aside for readers who know Kotlin. If you do not, read only the
Python example and the explanation after it.

Kotlin, using `BigDecimal` from a string:

```kotlin
import java.math.BigDecimal

val total = BigDecimal("0.10").add(BigDecimal("0.20"))
check(total == BigDecimal("0.30"))
```

Python, using `Decimal` from a string:

```python
from decimal import Decimal

total = Decimal("0.10") + Decimal("0.20")
assert total == Decimal("0.30")
```

In both languages the value must come from a string. Building it from a binary float such
as `0.1` carries the float's rounding error into the decimal value. You can see this yourself:

```bash
uv run python -c "from decimal import Decimal; print(Decimal(0.1)); print(Decimal('0.1')); print(0.1 + 0.2)"
```

```text
0.1000000000000000055511151231257827021181583404541015625
0.1
0.30000000000000004
```

## Common errors and fixes

Each error below was reproduced on a fresh clone. Folder paths are shortened to `/path/to/`;
the rest of each message is exactly as it appeared.

### `uv: command not found`

```text
bash: line 1: uv: command not found
```

uv is not installed, or its folder is not on your `PATH`. Install it from
<https://docs.astral.sh/uv/getting-started/installation/>, then open a new terminal and run
`uv --version`.

### `No module named 'labs'` when running from the wrong folder

Running the demo from a folder outside the repository:

```text
/path/to/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12: Error while finding module specification for 'labs.week01.demo' (ModuleNotFoundError: No module named 'labs')
```

Running it from inside `labs/week01`:

```text
/path/to/agentic-ai-engineering-lab/.venv/bin/python: Error while finding module specification for 'labs.week01.demo' (ModuleNotFoundError: No module named 'labs')
```

`python -m` looks for `labs` in the current folder. Fix: `cd` to the repository root (the
folder with `pyproject.toml`) and run `uv run python -m labs.week01.demo` again.

### `No module named 'labs'` when running the file by path

```bash
uv run python labs/week01/demo.py
```

```text
Traceback (most recent call last):
  File "/path/to/agentic-ai-engineering-lab/labs/week01/demo.py", line 10, in <module>
    from labs.week01.async_fetch import FakeMerchantDirectory, MerchantMetadata, fetch_all
ModuleNotFoundError: No module named 'labs'
```

When you give Python a file path, it uses that file's folder (`labs/week01`) as the import
root, so the package `labs` is not found. Fix: run it as a module with
`uv run python -m labs.week01.demo`. Note the dots instead of slashes and no `.py`.

### `pytest: command not found` or `No module named pytest`

Running pytest directly, without `uv run`, on a machine where pytest is not installed
globally:

```text
bash: line 1: pytest: command not found
```

```text
/usr/bin/python3: No module named pytest
```

pytest is installed only inside the project's `.venv`. Fix: run `uv sync --locked` once, then
always use `uv run pytest -q tests/week01`.

### `file or directory not found: tests/week01`

Running the test command from inside the `tests` folder:

```text
ERROR: file or directory not found: tests/week01


no tests ran in 0.00s
```

The path `tests/week01` is relative to the repository root. Fix: `cd` back to the root and
run the command again.

### `The lockfile at uv.lock needs to be updated`

This happens when `pyproject.toml` has been changed (for example a dependency was added) but
`uv.lock` was not regenerated. It was reproduced by adding a dependency to `pyproject.toml`
in a scratch clone:

```text
Resolved 15 packages in 167ms
error: The lockfile at `uv.lock` needs to be updated, but `--locked` was provided.

hint: To update the lockfile, run `uv lock`.
```

Fix: if you did not mean to change dependencies, undo your edit with
`git checkout -- pyproject.toml`. If you did mean to add one, run `uv lock`, then
`uv sync --locked`, and keep `pyproject.toml` and `uv.lock` together.

## What to try next

These are small local experiments. They change code on your machine only; use
`git checkout -- .` to undo them when you are done. Some of them will make a test in
`tests/week01/test_demo.py` fail, which is expected: the tests describe the original
behaviour.

1. **Change the timeout.** In `demo.py`, set `LOOKUP_TIMEOUT_S = 1.0` and run the demo again.
   `Sample Books` should now be `found`, because its 0.5 s delay fits inside the timeout.
2. **Break a row on purpose.** Copy `fixtures/synthetic/transactions.csv` to a new file, add
   a row with an amount like `1e3` or a currency like `gbp`, and call
   `load_transactions` on it from `uv run python`. Check which field and reason are reported.
3. **Try to mutate a record.** Load the fixture and assign to `result.records[0].amount`.
   Read the error you get, then look at `frozen=True` in `models.py`.
4. **Write a test first.** Add a test to `tests/week01/test_models.py` that checks
   `parse_amount("+7.00")` keeps its scale, run `uv run pytest -q tests/week01/test_models.py`,
   and see whether it passes.
5. **Add a third merchant.** Add an entry to `_demo_directory()` in `demo.py` with a delay of
   your choice and include its name in the list passed to `fetch_all`. Confirm that
   `Active lookups after run` is still `0`.

When you are comfortable with this week, move on to Week 02, which builds a typed FastAPI
service on top of these foundations. Its code is available at the `week-02` tag
(`git checkout week-02`) and on `main`, and its guide is `labs/week02/README.md`.

## Recorded results

A recorded run of the full quality gate for this week, with labels for how each result was
produced, is in [the Week 01 results](../../reports/week01/results.md).
