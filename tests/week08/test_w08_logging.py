"""Principal-scoped logs of an evaluation never carry hidden counts, IDs or statistics.

Applies the Week 06 and Week 07 review lessons to the Week 08 runner: every record logged
while cases run is captured at DEBUG level and checked against fixed formats; no record names
an out-of-scope document or uses a word about hidden data; and the scoped records stay
byte-identical when only out-of-scope documents change.
"""

from __future__ import annotations

import logging
import re

import pytest

from agentic_ai_lab.evaluation.dataset import (
    FrozenDataset,
    load_frozen_dataset,
    mentioned_documents,
)
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    EvaluationHarness,
    build_harness,
    leak_findings,
)
from agentic_ai_lab.rag.access import visible_chunks
from agentic_ai_lab.rag.identity import SIMULATED_PRINCIPALS

P = r"(?P<principal>[a-z][a-z0-9-]*)"
FORMATS = [
    re.compile(rf"^access principal={P} visible_chunks=\d+$"),
    re.compile(rf"^retrieve principal={P} outcome=(ok|no_evidence) hits=\d+$"),
    re.compile(rf"^bm25 principal={P} outcome=(ok|no_evidence) hits=\d+$"),
    re.compile(rf"^hybrid principal={P} outcome=(ok|no_evidence) candidates=\d+$"),
    re.compile(rf"^rerank principal={P} outcome=[a-z_]+ pool=\d+$"),
    re.compile(rf"^context principal={P} outcome=(ok|empty) excerpts=\d+$"),
    re.compile(
        rf"^answer principal={P} outcome=(answered|abstained) reason=[a-z_]+ citations=\d+$"
    ),
    re.compile(rf"^evaluation principal={P} case=w08-c\d\d outcome=(ran|error)$"),
]
FORBIDDEN_WORDS = ("hidden", "denied", "forbidden", "withheld", "total", "corpus")


def _scoped(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "principal=" in r.getMessage()]


def test_every_scoped_record_has_a_known_safe_format(
    caplog: pytest.LogCaptureFixture, harness: EvaluationHarness, dataset: FrozenDataset
) -> None:
    caplog.set_level(logging.DEBUG)
    for split in ("development", "holdout"):
        for config in (BASELINE_CONFIG, CANDIDATE_CONFIG):
            harness.run(split, config)  # type: ignore[arg-type]
    scoped = _scoped(caplog)
    assert any(m.startswith("evaluation principal=") for m in scoped)
    index = dataset.index
    allowed = {
        name: {c.document_key for c in visible_chunks(index, scope)}
        for name, scope in SIMULATED_PRINCIPALS.items()
    }
    for message in [r.getMessage() for r in caplog.records]:
        assert not any(word in message.lower() for word in FORBIDDEN_WORDS), message
    for message in scoped:
        match = next((f.match(message) for f in FORMATS if f.match(message)), None)
        assert match is not None, f"unexpected principal-scoped log format: {message}"
        assert not mentioned_documents(message) - allowed[match["principal"]]


def test_scoped_records_do_not_change_when_only_hidden_documents_change(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def teller_a_records(block: bool) -> list[str]:
        dataset = load_frozen_dataset(SIMULATED_PRINCIPALS)
        if block:
            dataset.index.block("tenant-a", "policy-04")
            dataset.index.block("tenant-b", "policy-02")
            dataset.index.delete("tenant-b", "policy-03")
        harness = build_harness(SIMULATED_PRINCIPALS, dataset)
        caplog.clear()
        samples: dict[str, list[float]] = {
            "answer_pipeline_total": [],
            "retrieval_select": [],
            "evaluation_scoring": [],
        }
        for case in dataset.cases:
            if case.server_fixture_id == "teller-a":
                row, _ = harness._case(case, CANDIDATE_CONFIG.pipeline, samples)
                assert row.leak_findings == 0
        return [m for m in _scoped(caplog) if "principal=teller-a" in m]

    caplog.set_level(logging.DEBUG)
    before = teller_a_records(block=False)
    after = teller_a_records(block=True)
    assert before and after == before


def test_the_leak_scan_counts_out_of_scope_identifiers_and_hidden_words() -> None:
    allowed = {"tenant-a/policy-03"}
    assert leak_findings(["context principal=teller-a outcome=ok excerpts=2"], allowed) == 0
    assert leak_findings(["cited tenant-a/policy-04/v1/structural-400/0001"], allowed) == 1
    assert leak_findings(["access principal=teller-a hidden_chunks=12"], allowed) == 1
    assert leak_findings(["retrieve principal=teller-a corpus=50"], allowed) == 1
    assert leak_findings(["synthetic://tenant-b/policy-05/v1 and tenant-a/policy-03"], allowed) == 1
