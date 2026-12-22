"""Shared helpers for the Week 04 tests. All data is synthetic and every provider is a mock."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from agentic_ai_lab.models.provider import (
    MOCK_MODEL_ID,
    Message,
    ProviderRequest,
    TextBlock,
    ToolSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "fixtures" / "synthetic" / "week04"

VALID_TEXT = json.dumps(
    {
        "summary": "The imported records are available for review.",
        "findings": ["The categorization fact is available."],
        "evidence_ids": ["E-001", "E-002"],
        "caveats": [],
    }
)

LOOKUP_TOOL = ToolSpec(
    name="lookup_evidence",
    description="Look up one evidence fact by ID.",
    input_schema={"type": "object", "properties": {"evidence_id": {"type": "string"}}},
)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def user(text: str = "Explain the evidence.") -> Message:
    return Message(role="user", content=(TextBlock(text=text),))


def make_request(**overrides: Any) -> ProviderRequest:
    values: dict[str, Any] = {
        "system": "You explain synthetic ledger evidence.",
        "messages": (user(),),
        "model": MOCK_MODEL_ID,
        "max_tokens": 256,
        "prompt_version": "test-v1",
    }
    values.update(overrides)
    return ProviderRequest(**values)


def usage(input_tokens: int | None = 10, output_tokens: int | None = 5) -> dict[str, Any]:
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "source": "mock"}


def text_step(
    text: str = VALID_TEXT, stop: str = "complete", tokens: tuple[int | None, int | None] = (10, 5)
) -> dict[str, Any]:
    return {
        "kind": "result",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": usage(*tokens),
    }


def tool_step(
    evidence_id: str = "E-003",
    *,
    tool_id: str = "toolu_01",
    name: str = "lookup_evidence",
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "kind": "result",
        "content": [
            {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "arguments": {"evidence_id": evidence_id} if arguments is None else arguments,
            }
        ],
        "stop_reason": "tool_use",
        "usage": usage(12, 6),
    }


def error_step(code: str, **extra: Any) -> dict[str, Any]:
    return {"kind": "error", "code": code, **extra}
