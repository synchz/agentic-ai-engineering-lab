"""Week 06 D01: the embedding contract and a deterministic fixed-vector embedder.

An embedding is a tuple of finite real numbers in a space defined by one `EmbeddingSpec`:
model ID, revision, dimension, metric, normalization and the query and document encoder
versions. Two vectors can only be compared when they come from the same spec. Equal
dimensions are not enough: a vector from revision `v2` is rejected by a `v1` store even if
both have 11 numbers, because the numbers would mean different things.

`FixedVectorEmbedder` does not run a model. It looks vectors up in the committed fixture
`fixtures/rag/fixed_vectors.json`:

- a document vector is keyed by the SHA-256 of the exact chunk text, so the same text gets
  the same vector in every tenant, and an unknown text is a typed `UnknownDocumentError`,
  never an invented vector;
- a query vector is keyed by the normalized query text (Unicode NFC, outer whitespace
  removed, case folded, inner whitespace runs collapsed to one space). A query the fixture
  does not list gets the reserved vector, which is orthogonal to every document vector, so
  it can never pass a positive threshold. That is fixture behavior only, not open-domain
  semantics.

The fixture vectors were authored with a small hand-written concept lexicon (see
`labs/week06/build_fixed_vectors.py`). Their similarities show how ranking, thresholds and
filters behave; they are not evidence of learned semantic quality. Nothing in this module
uses the network, a model file, an API key, the clock or randomness.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from agentic_ai_lab.models.strict_json import load_json_model
from agentic_ai_lab.rag.documents import ContentHash, text_digest

_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
DEFAULT_VECTORS_PATH: Final = REPO_ROOT / "fixtures" / "rag" / "fixed_vectors.json"
FIXTURE_VERSION: Final = "fixed-vectors-v1"
QUERY_NORMALIZATION: Final = "nfc-strip-casefold-collapse-whitespace-v1"
MAX_QUERY_CHARS: Final = 500
MAX_DIMENSION: Final = 64

Vector = tuple[float, ...]
EmbeddingKind = Literal["document", "query"]
QueryMatch = Literal["fixture_exact", "reserved_unmapped"]

_WHITESPACE = re.compile(r"\s+")
_Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9.-]{0,63}$")]


class EmbeddingError(ValueError):
    """Base class. `code` is stable; messages never quote document or query text."""

    code: str = "embedding_error"


class InvalidVectorError(EmbeddingError):
    """A vector is empty, has the wrong dimension, or holds a bool, a non-number, NaN,
    Infinity or only zeros."""

    code = "invalid_vector"


class IncompatibleEmbeddingError(EmbeddingError):
    """Two embedding specs differ (model, revision, dimension, metric or encoders)."""

    code = "incompatible_embedding"


class UnknownDocumentError(EmbeddingError):
    """The fixture has no vector for this exact document text."""

    code = "unknown_document"


class InvalidQueryError(EmbeddingError):
    """The query is not text, is blank, or is longer than `MAX_QUERY_CHARS`."""

    code = "invalid_query"


class EmbeddingSpec(BaseModel):
    """Everything that defines one embedding space. Vectors from different specs never mix."""

    model_config = _STRICT

    model_id: _Name
    revision: _Name
    dimension: Annotated[int, Field(ge=2, le=MAX_DIMENSION)]
    metric: Literal["cosine"]
    normalization: Literal["none"]
    """Vectors are stored as authored. Cosine divides by both lengths, so it does not depend
    on magnitude; no second (L2 normalized) copy is kept."""
    document_encoder: _Name
    query_encoder: _Name
    query_normalization: Literal["nfc-strip-casefold-collapse-whitespace-v1"]

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of the whole spec."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()

    @property
    def identity(self) -> str:
        """Short ID stored with every vector: `fixed-policy-vectors@v1#<16 hex digits>`.

        The digest covers every field, so the same model ID and revision with another
        dimension or encoder gives a different identity.
        """
        return f"{self.model_id}@{self.revision}#{self.fingerprint()[:16]}"


def check_compatible(expected: EmbeddingSpec, actual: EmbeddingSpec) -> None:
    """Raise `IncompatibleEmbeddingError` unless the two specs are identical."""
    if expected == actual:
        return
    differing = [
        name
        for name in EmbeddingSpec.model_fields
        if getattr(expected, name) != getattr(actual, name)
    ]
    raise IncompatibleEmbeddingError(
        f"embedding specs differ in {', '.join(differing)}; re-embed instead of mixing spaces"
    )


def validate_vector(values: object, dimension: int, what: str = "vector") -> Vector:
    """A finite, non-zero real vector of exactly `dimension` numbers, as a tuple of floats.

    Bools are rejected even though Python treats them as integers.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise InvalidVectorError(f"{what} must be a sequence of numbers")
    if len(values) != dimension:
        raise InvalidVectorError(f"{what} must have dimension {dimension}, got {len(values)}")
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise InvalidVectorError(f"{what} must contain only real numbers")
        try:
            number = float(value)
        except OverflowError:
            raise InvalidVectorError(f"{what} contains a number too large for a float") from None
        if not math.isfinite(number):
            raise InvalidVectorError(f"{what} must contain only finite numbers")
        result.append(number)
    if not any(result):
        raise InvalidVectorError(f"{what} must not be the zero vector (cosine is undefined)")
    return tuple(result)


def normalize_query(query: object) -> str:
    """Deterministic query normalization used for fixture lookup.

    Unicode NFC, outer whitespace removed, `str.casefold`, inner whitespace runs replaced by
    one space. No stemming, no stop words and no hashing with Python's randomized `hash`.
    """
    if not isinstance(query, str):
        raise InvalidQueryError("query must be text")
    normalized = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", query).strip().casefold())
    if not normalized:
        raise InvalidQueryError("query must not be blank")
    if len(normalized) > MAX_QUERY_CHARS:
        raise InvalidQueryError(f"query must be at most {MAX_QUERY_CHARS} characters")
    return normalized


@dataclass(frozen=True, slots=True)
class Embedding:
    """One validated vector and the spec identity it belongs to."""

    spec_identity: str
    kind: EmbeddingKind
    vector: Vector
    query_match: QueryMatch | None = None
    """For queries: `fixture_exact` when the fixture lists the normalized query, otherwise
    `reserved_unmapped`. Always None for documents."""


class Embedder(Protocol):
    """Turns document text and query text into vectors of one spec.

    Separate methods exist because real models often encode queries and documents with
    different prompts; both must still return vectors of the same space.
    """

    @property
    def spec(self) -> EmbeddingSpec: ...

    @property
    def mode(self) -> str:
        """A label for results, such as `illustrative_fixed_vectors`."""
        ...

    def embed_document(self, text: str) -> Embedding: ...

    def embed_query(self, query: str) -> Embedding: ...


# --- the committed fixture --------------------------------------------------------------


class AxisEntry(BaseModel):
    """One named coordinate of the fixed space and the lexicon terms that authored it."""

    model_config = _STRICT

    index: Annotated[int, Field(ge=0)]
    name: _Name
    terms: Annotated[tuple[str, ...], Field(max_length=64)]


class DocumentVectorEntry(BaseModel):
    """A document vector keyed by chunk text digest. `example_source` is a reading aid."""

    model_config = _STRICT

    content_hash: ContentHash
    example_source: Annotated[str, StringConstraints(max_length=120)]
    vector: tuple[float, ...]


class QueryVectorEntry(BaseModel):
    """A query vector keyed by the normalized query text, and nothing else: no case ID,
    no principal and no expected source can select a vector."""

    model_config = _STRICT

    query: Annotated[str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS)]
    vector: tuple[float, ...]


class FixedVectorFixture(BaseModel):
    """`fixtures/rag/fixed_vectors.json`. Validated as a whole; nothing partial is used."""

    model_config = _STRICT

    fixture_version: Literal["fixed-vectors-v1"]
    provenance: Literal["hand_written_concept_lexicon"]
    spec: EmbeddingSpec
    axes: tuple[AxisEntry, ...]
    reserved_axis: Annotated[int, Field(ge=0)]
    documents: Annotated[tuple[DocumentVectorEntry, ...], Field(min_length=1, max_length=1000)]
    queries: Annotated[tuple[QueryVectorEntry, ...], Field(max_length=1000)]

    @model_validator(mode="after")
    def _consistent(self) -> FixedVectorFixture:
        dimension = self.spec.dimension
        if [axis.index for axis in self.axes] != list(range(dimension)):
            raise ValueError("axes must be numbered 0 to dimension - 1 in order")
        if not 0 <= self.reserved_axis < dimension:
            raise ValueError("reserved_axis must be one of the axes")
        if self.axes[self.reserved_axis].terms:
            raise ValueError("the reserved axis must have no lexicon terms")
        hashes = [entry.content_hash for entry in self.documents]
        if len(set(hashes)) != len(hashes):
            raise ValueError("each document content_hash must appear once")
        queries = [entry.query for entry in self.queries]
        if len(set(queries)) != len(queries):
            raise ValueError("each query must appear once")
        for entry in self.documents:
            vector = _fixture_vector(entry.vector, dimension, "document vector")
            if vector[self.reserved_axis] != 0.0:
                raise ValueError("document vectors must leave the reserved axis at zero")
        for entry in self.queries:
            _fixture_vector(entry.vector, dimension, "query vector")
            try:
                normalized = normalize_query(entry.query)
            except InvalidQueryError as err:
                raise ValueError(f"fixture query is invalid: {err}") from None
            if normalized != entry.query:
                raise ValueError("fixture queries must be stored in normalized form")
        return self

    def reserved_vector(self) -> Vector:
        return tuple(1.0 if i == self.reserved_axis else 0.0 for i in range(self.spec.dimension))


def _fixture_vector(values: Sequence[float], dimension: int, what: str) -> Vector:
    try:
        return validate_vector(values, dimension, what)
    except InvalidVectorError as err:
        raise ValueError(str(err)) from None


def load_fixed_vectors(path: Path = DEFAULT_VECTORS_PATH) -> FixedVectorFixture:
    """Read and validate the fixture. Raises `FixtureError` with a one-line reason."""
    return load_json_model(path, FixedVectorFixture)


class FixedVectorEmbedder:
    """An `Embedder` backed only by the committed fixture. No model, no network."""

    def __init__(self, fixture: FixedVectorFixture) -> None:
        self._fixture = fixture
        self._documents: Mapping[str, Vector] = {
            entry.content_hash: tuple(entry.vector) for entry in fixture.documents
        }
        self._queries: Mapping[str, Vector] = {
            entry.query: tuple(entry.vector) for entry in fixture.queries
        }
        self._reserved = fixture.reserved_vector()

    @classmethod
    def from_fixture(cls, path: Path = DEFAULT_VECTORS_PATH) -> FixedVectorEmbedder:
        return cls(load_fixed_vectors(path))

    @property
    def spec(self) -> EmbeddingSpec:
        return self._fixture.spec

    @property
    def mode(self) -> str:
        return "illustrative_fixed_vectors"

    @property
    def fixture(self) -> FixedVectorFixture:
        return self._fixture

    def has_document(self, text: str) -> bool:
        return text_digest(text) in self._documents

    def embed_document(self, text: str) -> Embedding:
        """The fixture vector for this exact text. Raises `UnknownDocumentError`."""
        if not isinstance(text, str) or not text:
            raise UnknownDocumentError("document text must be a non-empty string")
        digest = text_digest(text)
        vector = self._documents.get(digest)
        if vector is None:
            # Only a digest prefix is named, never the text.
            raise UnknownDocumentError(
                f"no fixture vector for document text {digest[:19]}...; add it to the fixture"
                " and re-sync instead of inventing one"
            )
        return Embedding(self.spec.identity, "document", vector)

    def embed_query(self, query: str) -> Embedding:
        """The fixture vector for the normalized query, or the reserved vector."""
        normalized = normalize_query(query)
        vector = self._queries.get(normalized)
        if vector is None:
            return Embedding(self.spec.identity, "query", self._reserved, "reserved_unmapped")
        return Embedding(self.spec.identity, "query", vector, "fixture_exact")
