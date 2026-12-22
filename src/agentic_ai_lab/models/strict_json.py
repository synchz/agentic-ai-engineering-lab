"""Strict JSON parsing shared by the Week 04 validators and fixture loaders.

`json.loads` quietly keeps the last value when an object repeats a key, and accepts the
non-standard constants `NaN`, `Infinity` and `-Infinity`. Both are ambiguous, so this parser
rejects them before any Pydantic model sees the data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError


class StrictJsonError(ValueError):
    """The text is not one strict JSON document. `reason` is a fixed category, never input."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError("duplicate_key")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise StrictJsonError("non_standard_constant")


def loads_strict(text: str) -> Any:
    """Parse exactly one JSON document, rejecting duplicate keys and NaN/Infinity.

    Leading and trailing whitespace is allowed, as in the JSON standard. Anything else around
    the document (prose, markdown fences, a second object) makes it invalid.
    """
    if not isinstance(text, str):
        raise StrictJsonError("not_text")
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise StrictJsonError("invalid_json") from None


class FixtureError(ValueError):
    """A committed Week 04 fixture is missing or invalid. The message names file and place."""


def load_json_model[ModelT: BaseModel](path: Path, model: type[ModelT]) -> ModelT:
    """Read a strict JSON fixture file into a Pydantic model.

    The text is first checked by `loads_strict` (duplicate keys, constants) and then
    validated by Pydantic in JSON mode, where arrays may fill tuple fields but no other type
    is coerced. Raises `FixtureError` with a one-line reason.
    """
    text = read_json_text(path)
    try:
        return model.model_validate_json(text)
    except ValidationError as err:
        raise FixtureError(f"{path}: {describe_validation_error(err)}") from None


def validate_json_model[ModelT: BaseModel](text: str, model: type[ModelT]) -> ModelT:
    """Strict JSON check then Pydantic JSON-mode validation of in-memory text."""
    loads_strict(text)
    return model.model_validate_json(text)


def read_json_text(path: Path) -> str:
    """Read a fixture file and check it is one strict JSON document. Returns the text."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FixtureError(f"{path}: file not found") from None
    except (OSError, UnicodeDecodeError) as err:
        raise FixtureError(f"{path}: cannot be read ({type(err).__name__})") from None
    try:
        loads_strict(text)
    except StrictJsonError as err:
        reason = "malformed JSON" if err.reason == "invalid_json" else err.reason.replace("_", " ")
        raise FixtureError(f"{path}: {reason}") from None
    return text


def describe_validation_error(error: ValidationError) -> str:
    """The first Pydantic problem as `location: message`, without echoing the input value."""
    first = error.errors(include_input=False, include_url=False)[0]
    location = ".".join(str(part) for part in first["loc"]) or "document"
    return f"{location}: {first['msg']}"
