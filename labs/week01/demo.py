"""Week 01 demo: import synthetic transactions, summarise them and run a simulated lookup.

Run with: uv run python -m labs.week01.demo
Account ids are never printed.
"""

import asyncio
from pathlib import Path

from labs.week01.async_fetch import FakeMerchantDirectory, MerchantMetadata, fetch_all
from labs.week01.csv_import import load_transactions
from labs.week01.models import sum_by_currency

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "fixtures" / "synthetic" / "transactions.csv"

LOOKUP_TIMEOUT_S = 0.1


def _demo_directory() -> FakeMerchantDirectory:
    entries = {
        "Corner Grocer": MerchantMetadata("Corner Grocer", "groceries", "GB"),
        "Sample Books": MerchantMetadata("Sample Books", "books", "GB"),
    }
    # Sample Books answers too slowly on purpose, so its lookup times out.
    delays = {"Corner Grocer": 0.01, "Sample Books": 0.5}
    return FakeMerchantDirectory(entries, delays)


def plural(count: int, singular: str, plural_form: str) -> str:
    """Return "1 row" for one and "N rows" for any other count."""
    return f"{count} {singular if count == 1 else plural_form}"


def main() -> int:
    print("Week 01 transaction lab demo (synthetic data)")

    result = load_transactions(FIXTURE)
    loaded = plural(len(result.records), "record", "records")
    print(f"Loaded {loaded} from {FIXTURE.relative_to(REPO_ROOT)}")

    print(f"Rejected {plural(len(result.errors), 'row', 'rows')}:")
    for error in result.errors:
        print(f"  row {error.row}: {error.field}: {error.reason}")

    print("Totals by currency:")
    for currency, total in sorted(sum_by_currency(result.records).items()):
        print(f"  {currency} {total}")

    directory = _demo_directory()
    print(f"Merchant lookup (timeout {LOOKUP_TIMEOUT_S}s):")
    lookups = asyncio.run(fetch_all(directory, ["Corner Grocer", "Sample Books"], LOOKUP_TIMEOUT_S))
    for lookup in lookups:
        line = f"  {lookup.name}: {lookup.outcome}"
        if lookup.metadata is not None:
            line += f" ({lookup.metadata.category}, {lookup.metadata.country})"
        print(line)
    print(f"Active lookups after run: {directory.active_requests}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
