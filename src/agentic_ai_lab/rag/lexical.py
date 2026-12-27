"""Week 07 D01: a transparent BM25 sparse retriever over scope-filtered Week 05 chunks.

**Tokenizer** (`TOKENIZER_VERSION`, `bm25-nfc-casefold-joined-alnum-v1`):

1. Unicode NFC normalization, then `str.casefold` (so `Café` and `CAFÉ` both become `café`).
2. A token is a run of Unicode letters or digits (`[^\\W_]+`). Runs joined by exactly one
   of the characters `-`, `.`, `/` or `,` with no space stay ONE token, so exact identifiers
   and amounts such as `INV-2026-0042`, `10,000.00` and `25.00` are kept whole. A joiner at
   the end of a word (`days.`) is punctuation and is dropped.
3. The stop words in `STOPWORDS` (the same list as the Week 05 keyword baseline) are removed.
   Nothing else is removed: no stemming, no synonyms, no spelling correction and no external
   language resource. `dispute` and `disputes` are different tokens.

**Scoring** (Okapi BM25 with the non-negative Lucene IDF):

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(q, d) = sum over distinct query tokens t present in d of
                  idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avgdl))

`N` is the number of eligible chunks, `df(t)` how many eligible chunks contain `t`, `tf(t, d)`
how often `t` occurs in chunk `d`, `len(d)` its token count and `avgdl` the mean token count
of the eligible chunks. A repeated query token counts once. Defaults: `k1 = 1.2`, `b = 0.75`.

**Scope-local statistics.** A `BM25Index` is built only from the chunks one trusted scope may
see right now (`visible_chunks`). A denied chunk therefore cannot change `N`, `df`, `avgdl`
or any score, and is never tokenized for that request. The index is rebuilt for every
search: the corpus is tiny, and a shared global index would let hidden documents shape the
statistics.

A BM25 score is a sum of term weights in its own unit. It is not a probability, it is not on
the cosine scale, and it is never added to or compared with a cosine. BM25 matches words, not
meaning: a paraphrase with no shared token scores zero.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from agentic_ai_lab.rag.access import MAX_TOP_K, AccessScope, visible_chunks
from agentic_ai_lab.rag.documents import Chunk
from agentic_ai_lab.rag.embeddings import MAX_QUERY_CHARS, InvalidQueryError
from agentic_ai_lab.rag.ingestion import DocumentIndex

_LOG = logging.getLogger(__name__)
_STRICT = ConfigDict(strict=True, extra="forbid", frozen=True)

TOKENIZER_VERSION: Final = "bm25-nfc-casefold-joined-alnum-v1"
DEFAULT_K1: Final = 1.2
DEFAULT_B: Final = 0.75
MAX_K1: Final = 3.0

_TOKEN = re.compile(r"[^\W_]+(?:[-./,][^\W_]+)*")
STOPWORDS: Final = frozenset(
    "a an and are as at be by can do does for from how in is it of on or the to what when "
    "which who with within".split()
)
"""The Week 05 keyword baseline list, repeated here so BM25 does not import a private name."""


class LexicalError(Exception):
    """Base class. Messages never quote document text or name a chunk outside the scope."""

    code: str = "lexical_error"


class InvalidBM25ParametersError(LexicalError, ValueError):
    """`k1` or `b` is not a finite number in its documented range."""

    code = "invalid_bm25_parameters"


def tokenize(text: str) -> tuple[str, ...]:
    """Every token of `text` in order, repeats kept, stop words removed."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    folded = unicodedata.normalize("NFC", text).casefold()
    return tuple(token for token in _TOKEN.findall(folded) if token not in STOPWORDS)


def query_tokens(query: object) -> tuple[str, ...]:
    """Distinct query tokens in first-seen order. Raises `InvalidQueryError` for a query that
    is not text, is blank or is longer than the Week 06 limit."""
    if not isinstance(query, str):
        raise InvalidQueryError("query must be text")
    if not query.strip():
        raise InvalidQueryError("query must not be blank")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidQueryError(f"query must be at most {MAX_QUERY_CHARS} characters")
    return tuple(dict.fromkeys(tokenize(query)))


def _parameter(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidBM25ParametersError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise InvalidBM25ParametersError(f"{name} is too large for a float") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise InvalidBM25ParametersError(f"{name} must be a finite number in [{low}, {high}]")
    return number


@dataclass(frozen=True, slots=True)
class BM25Parameters:
    """`k1` in [0, 3] controls term-frequency saturation; `b` in [0, 1] controls length
    normalization (0 means none, 1 means full)."""

    k1: float = DEFAULT_K1
    b: float = DEFAULT_B

    def __post_init__(self) -> None:
        object.__setattr__(self, "k1", _parameter(self.k1, "k1", 0.0, MAX_K1))
        object.__setattr__(self, "b", _parameter(self.b, "b", 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class _Doc:
    chunk: Chunk
    frequencies: Mapping[str, int]
    length: int


class BM25Index:
    """An immutable BM25 index over one fixed set of eligible chunks.

    Build it only from chunks a trusted scope may see. Chunks are kept sorted by chunk ID;
    a repeated chunk ID raises `ValueError`. Every statistic comes from these chunks alone.
    """

    def __init__(self, chunks: Sequence[Chunk], params: BM25Parameters | None = None) -> None:
        self._params = params or BM25Parameters()
        ordered = sorted(chunks, key=lambda chunk: chunk.chunk_id)
        ids = [chunk.chunk_id for chunk in ordered]
        if len(set(ids)) != len(ids):
            raise ValueError("an index must not repeat a chunk ID")
        docs: list[_Doc] = []
        document_frequency: Counter[str] = Counter()
        for chunk in ordered:
            tokens = tokenize(chunk.text)
            frequencies = Counter(tokens)
            docs.append(_Doc(chunk, dict(frequencies), len(tokens)))
            document_frequency.update(frequencies.keys())
        self._docs = tuple(docs)
        self._df: Mapping[str, int] = dict(document_frequency)
        total = sum(doc.length for doc in docs)
        self._avgdl = total / len(docs) if docs else 0.0

    @property
    def params(self) -> BM25Parameters:
        return self._params

    @property
    def size(self) -> int:
        """N, the number of eligible chunks."""
        return len(self._docs)

    @property
    def average_length(self) -> float:
        return self._avgdl

    def document_frequency(self, token: str) -> int:
        return self._df.get(token, 0)

    def idf(self, token: str) -> float:
        """Lucene BM25 IDF, always > 0 for a token that occurs in at least one chunk."""
        n = len(self._docs)
        df = self._df.get(token, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> tuple[tuple[float, Chunk], ...]:
        """Every eligible chunk with a positive score, unsorted (chunk ID order).

        Raises `InvalidQueryError`. A query with no token left after stop words, an empty
        index or no shared token gives an empty tuple.
        """
        tokens = query_tokens(query)
        if not tokens or not self._docs:
            return ()
        k1, b = self._params.k1, self._params.b
        avgdl = self._avgdl
        weights = {token: self.idf(token) for token in tokens if token in self._df}
        scored: list[tuple[float, Chunk]] = []
        for doc in self._docs:
            parts: list[float] = []
            for token, idf in weights.items():
                tf = doc.frequencies.get(token, 0)
                if tf:
                    norm = 1.0 - b + b * (doc.length / avgdl if avgdl else 0.0)
                    parts.append(idf * tf * (k1 + 1.0) / (tf + k1 * norm))
            if parts:
                scored.append((math.fsum(parts), doc.chunk))
        return tuple(scored)


class BM25Hit(BaseModel):
    """One ranked sparse result: IDs and a native BM25 score. No text."""

    model_config = _STRICT

    rank: Annotated[int, Field(ge=1, le=MAX_TOP_K)]
    chunk_id: str
    source_id: str
    source_locator: str
    score: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    """BM25 sum of term weights. Its own unit: not a probability and not a cosine."""


class BM25Result(BaseModel):
    """The outcome of one scoped BM25 search. `no_evidence` always has an empty hit list."""

    model_config = _STRICT

    status: Literal["ok", "no_evidence"]
    hits: tuple[BM25Hit, ...]
    metric: Literal["bm25"] = "bm25"
    score_note: Literal["bm25 term-weight sum; not a probability and not comparable to cosine"] = (
        "bm25 term-weight sum; not a probability and not comparable to cosine"
    )
    tokenizer: Literal["bm25-nfc-casefold-joined-alnum-v1"] = TOKENIZER_VERSION
    k1: float
    b: float
    top_k: int


SparseCandidate = tuple[float, Chunk]


class SparseRetriever(Protocol):
    """What hybrid retrieval needs from a sparse branch.

    `score_eligible` receives the trusted eligible chunks (already filtered by scope) and
    returns EVERY eligible chunk with a positive score, in any order, before any top-k cut.
    The caller validates each candidate and only then sorts and cuts.
    """

    @property
    def params(self) -> BM25Parameters: ...

    def score_eligible(
        self, query: str, eligible: Mapping[str, Chunk]
    ) -> Sequence[SparseCandidate]: ...


class BM25Retriever:
    """The default sparse branch: a fresh scope-local `BM25Index` per search."""

    def __init__(self, params: BM25Parameters | None = None) -> None:
        self._params = params or BM25Parameters()

    @property
    def params(self) -> BM25Parameters:
        return self._params

    def score_eligible(
        self, query: str, eligible: Mapping[str, Chunk]
    ) -> tuple[SparseCandidate, ...]:
        if not eligible:
            query_tokens(query)  # a blank query is still an error
            return ()
        return BM25Index(tuple(eligible.values()), self._params).score_all(query)


def rank_sparse(scored: Sequence[SparseCandidate], top_k: int) -> tuple[BM25Hit, ...]:
    """Descending score, then ascending chunk ID, then the first `top_k`."""
    ordered = sorted(scored, key=lambda item: (-item[0], item[1].chunk_id))[:top_k]
    return tuple(
        BM25Hit(
            rank=position,
            chunk_id=chunk.chunk_id,
            source_id=chunk.locator.source_uri,
            source_locator=chunk.locator.uri,
            score=score,
        )
        for position, (score, chunk) in enumerate(ordered, start=1)
    )


def bm25_search(
    index: DocumentIndex,
    scope: AccessScope,
    query: str,
    top_k: int = 3,
    params: BM25Parameters | None = None,
) -> BM25Result:
    """Scoped BM25 over the chunks `scope` may see now. Raises `InvalidQueryError` and
    `ValueError` (top_k). Logs only the principal, the outcome and the returned hit count."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")
    if not isinstance(scope, AccessScope):
        raise TypeError("scope must be a trusted AccessScope")
    retriever = BM25Retriever(params)
    eligible = {chunk.chunk_id: chunk for chunk in visible_chunks(index, scope)}
    hits = rank_sparse(retriever.score_eligible(query, eligible), top_k)
    outcome = "ok" if hits else "no_evidence"
    _LOG.info("bm25 principal=%s outcome=%s hits=%d", scope.principal_id, outcome, len(hits))
    return BM25Result(
        status=outcome,
        hits=hits,
        k1=retriever.params.k1,
        b=retriever.params.b,
        top_k=top_k,
    )
