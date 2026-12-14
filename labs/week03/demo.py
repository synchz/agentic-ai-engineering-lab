"""Week 03 demo: ML basics, similarity, tokens, attention and ranking on synthetic merchants.

Run with: uv run python -m labs.week03.demo

Everything runs on the CPU from committed files. No model is loaded and no network is used.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import numpy as np

from agentic_ai_lab.models.attention import scaled_dot_product_attention
from agentic_ai_lab.models.embedding_experiment import (
    ExperimentResult,
    MethodOutcome,
    QueryComparison,
    VectorFixture,
    compare_rankings,
    load_vectors,
)
from agentic_ai_lab.models.ml_baseline import (
    FixtureError,
    MerchantPair,
    classification_metrics,
    format_ratio,
    load_pairs,
    predict_rule,
    split_pairs,
)
from agentic_ai_lab.models.similarity import (
    cosine_similarity,
    cosine_similarity_numpy,
    lexical_overlap,
    lexical_tokens,
    sample_index,
    softmax,
)
from agentic_ai_lab.models.token_experiment import (
    MODEL_ID,
    TOKENIZER_ALGORITHM,
    LabTokenizer,
    TokenizerArtifactError,
    inspect_text,
    load_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "fixtures" / "synthetic" / "week03"
PAIRS_FILE = "merchant_pairs.json"
VECTORS_FILE = "merchant_vectors.json"
TOKENIZER_FILE = "tokenizer.json"

SPLIT_SEED = 20261221
SAMPLE_SEEDS = (1, 2, 3, 4, 5)

TOKEN_EXAMPLES = (
    ("English", "The bakery opens at nine."),
    ("merchant", "Maple Fern Bakery"),
    ("spacing", "maple-fern   BAKERY!"),
    ("code", "total = price * 2"),
    ("abbreviation", "NRTH STAR CYCLES"),
    ("subwords", "Northstar Cycle Works"),
    ("accent", "Café"),
    ("Hindi", "नमस्ते दुनिया"),
    ("empty", ""),
    ("whitespace", "   "),
)

# Three positions of the text "maple fern bakery". Hand-picked numbers, not from any model.
ATTENTION_POSITIONS = ("maple", "fern", "bakery")
ATTENTION_Q = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
ATTENTION_K = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
ATTENTION_V = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))


def main(fixture_dir: Path = FIXTURE_DIR) -> int:
    try:
        pairs = load_pairs(fixture_dir / PAIRS_FILE)
        vectors = load_vectors(fixture_dir / VECTORS_FILE, pairs)
        tokenizer = load_tokenizer(fixture_dir / TOKENIZER_FILE)
        # Check the split and ranking rules before printing anything, so a fixture that
        # loads but breaks them fails cleanly instead of halfway through the output.
        split_pairs(pairs, seed=SPLIT_SEED)
        compare_rankings(pairs, vectors)
    except (FixtureError, TokenizerArtifactError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except ValueError as err:
        # The split and ranking rules check the labeled pairs file.
        print(f"error: {fixture_dir / PAIRS_FILE}: {err}", file=sys.stderr)
        return 1

    print("Week 03: ML intuition, transformers and embeddings")
    print("CPU only | synthetic data | local tokenizer | hand-authored illustrative vectors")
    print("No model is loaded and no network is used.")
    print(f"tokenizers {version('tokenizers')} | numpy {version('numpy')}")
    print(f"Fixtures in {_relative(fixture_dir)}:")
    for name in (PAIRS_FILE, VECTORS_FILE, TOKENIZER_FILE):
        digest = hashlib.sha256((fixture_dir / name).read_bytes()).hexdigest()
        print(f"  {name} sha256 {digest}")

    _section_ml(pairs)
    _section_similarity()
    _section_tokens(tokenizer)
    _section_attention()
    _section_ranking(pairs, vectors)
    print()
    print("Demo complete: all five stages ran on committed synthetic fixtures.")
    return 0


def _section_ml(pairs: Sequence[MerchantPair]) -> None:
    print()
    print("1. ML mental model: fixed rule baseline on labeled pairs")
    print(f"   {len(pairs)} labeled pairs, {len({p.group_id for p in pairs})} groups")
    print("   Rule: match only if names are equal after normalization (nothing is trained)")
    split = split_pairs(pairs, seed=SPLIT_SEED)
    print(f"   Group split with seed {SPLIT_SEED}:")
    for name, part in split.partitions():
        positives = sum(p.is_match for p in part)
        groups = ", ".join(split.groups(name))
        print(
            f"     {name:<10} {len(part)} pairs ({positives} match, "
            f"{len(part) - positives} no match) groups: {groups}"
        )
    print("   Train: a fixed rule has no weights, so there is nothing to fit on these pairs.")
    for name, part in split.partitions():
        if name == "train":
            continue
        print(f"   {name.capitalize()} predictions:")
        predictions = []
        for pair in part:
            predicted = predict_rule(pair.query_text, pair.candidate_text)
            predictions.append(predicted)
            outcome = _outcome_name(pair.is_match, predicted)
            print(
                f"     {pair.pair_id} {pair.query_text!r} vs {pair.candidate_text!r}: "
                f"label={_yes_no(pair.is_match)} predicted={_yes_no(predicted)} {outcome}"
            )
        _print_metrics(f"{name} metrics", [p.is_match for p in part], predictions)
    test_labels = [p.is_match for p in split.test]
    _print_metrics("Always 'no match' on test", test_labels, [False] * len(test_labels))
    skewed = [True] + [False] * 9
    _print_metrics("Always 'no match' on 1 match in 10", skewed, [False] * len(skewed))
    print("   Accuracy can look fine while recall is 0: the rule never finds a real alias.")
    print("   The test split was scored once, after the rule was fixed; nothing was tuned on it.")


def _section_similarity() -> None:
    print()
    print("2. Similarity: vectors, cosine, lexical overlap, softmax")
    for label, right in (
        ("identical", (1.0, 0.0)),
        ("orthogonal", (0.0, 1.0)),
        ("opposite", (-1.0, 0.0)),
        ("45 degrees", (1.0, 1.0)),
    ):
        python_value = cosine_similarity((1.0, 0.0), right)
        numpy_value = cosine_similarity_numpy((1.0, 0.0), right)
        print(
            f"   cosine([1, 0], {_vec(right)}) {label:<10} = {python_value:+.4f} "
            f"(NumPy {numpy_value:+.4f})"
        )
    try:
        cosine_similarity((0.0, 0.0), (1.0, 0.0))
    except ValueError as err:
        print(f"   cosine([0, 0], [1, 0]) -> ValueError: {err}")
    left, right = "Maple Fern Bakery", "Maple Fern Brewery"
    shared = sorted(lexical_tokens(left) & lexical_tokens(right))
    union = sorted(lexical_tokens(left) | lexical_tokens(right))
    print(
        f"   lexical_overlap({left!r}, {right!r}) = {lexical_overlap(left, right):.4f} "
        f"({len(shared)} shared of {len(union)} words)"
    )
    print(f"   lexical_overlap('', '') = {lexical_overlap('', ''):.4f} (no words is no evidence)")
    logits = (2.0, 1.0, 0.0)
    probabilities = softmax(logits)
    print(f"   softmax({_vec(logits)}) = {_vec(probabilities)}")
    print(f"   softmax([1000, 1000]) = {_vec(softmax((1000.0, 1000.0)))}")
    draws = [sample_index(probabilities, seed=seed) for seed in SAMPLE_SEEDS]
    print(f"   sample_index with seeds {list(SAMPLE_SEEDS)} -> {draws}")
    print("   Softmax weights compare scores with each other. They are not the chance of truth.")


def _section_tokens(tokenizer: LabTokenizer) -> None:
    print()
    print("3. Tokens: a real WordPiece tokenizer with a tiny hand-written vocabulary")
    print(
        f"   id {tokenizer.tokenizer_id} | algorithm {TOKENIZER_ALGORITHM} | "
        f"vocabulary {tokenizer.vocab_size} | model_id {MODEL_ID}"
    )
    print(f"   artifact sha256 {tokenizer.sha256}")
    print("   kind         | chars | words | tokens | unk | text -> tokens (ids)")
    for kind, text in TOKEN_EXAMPLES:
        obs = inspect_text(text, tokenizer)
        pieces = " ".join(obs.tokens) or "(none)"
        ids = " ".join(str(i) for i in obs.token_ids) or "-"
        print(
            f"   {kind:<12} | {obs.char_count:>5} | {obs.word_count:>5} | {obs.token_count:>6} | "
            f"{obs.unknown_count:>3} | {text!r} -> {pieces} ({ids})"
        )
    print("   These counts belong to this toy vocabulary only. They do not predict how any")
    print("   hosted model counts tokens, its context use or its cost.")


def _section_attention() -> None:
    print()
    print("4. Attention: one head, fixed Q/K/V, no training")
    print(f"   positions: {', '.join(f'{i}={w}' for i, w in enumerate(ATTENTION_POSITIONS))}")
    q = np.array(ATTENTION_Q)
    k = np.array(ATTENTION_K)
    v = np.array(ATTENTION_V)
    print(f"   shapes: Q {q.shape}  K {k.shape}  V {v.shape}")
    full = scaled_dot_product_attention(q, k, v)
    causal = scaled_dot_product_attention(q, k, v, causal=True)
    _print_matrix(f"scores = Q @ K.T / sqrt({q.shape[1]}) {full.scores.shape}", full.scores)
    _print_matrix(f"weights, full attention {full.weights.shape}", full.weights)
    _print_matrix(f"output = weights @ V {full.output.shape}", full.output)
    if causal.mask is not None:
        _print_matrix(f"causal mask (1 = allowed) {causal.mask.shape}", causal.mask.astype(float))
    _print_matrix(f"weights, causal {causal.weights.shape}", causal.weights)
    _print_matrix(f"output, causal {causal.output.shape}", causal.output)
    print("   With the causal mask, 'maple' sees only itself, so its output is exactly V[0].")
    print("   Attention mixes value rows by relevance. It does not decide that names match.")


def _section_ranking(pairs: Sequence[MerchantPair], vectors: VectorFixture) -> None:
    print()
    print("5. Ranking: lexical overlap vs hand-authored illustrative vectors")
    print(
        f"   vectors: {vectors.provenance}, {vectors.version}, dimension {vectors.dimension} "
        f"({', '.join(vectors.axes)})"
    )
    split = split_pairs(pairs, seed=SPLIT_SEED)
    split_of = {p.query_id: name for name, part in split.partitions() for p in part}
    result = compare_rankings(pairs, vectors, k=3)
    print(
        f"   All {result.query_count} queries and {result.pair_count} pairs are ranked; nothing "
        "is fitted, so no split is needed. Scores never read labels."
    )
    print(
        f"   k={result.k}, each query has {_pool_sizes(result)} candidates, so effective k is "
        f"{_effective_ks(result)}. Rows: method, rank, candidate, score, label."
    )
    for comparison in result.comparisons:
        print(
            f"   {comparison.query_id} {comparison.query_text!r} [{split_of[comparison.query_id]}]"
            f" positives: {', '.join(comparison.positive_ids)}"
        )
        for outcome in (comparison.lexical, comparison.dense):
            for ranked in outcome.ranked:
                label = "match" if ranked.is_match else "NO MATCH"
                print(
                    f"     {outcome.method:<18} {ranked.rank}  {ranked.candidate_id} "
                    f"{ranked.candidate_text!r:<32} {ranked.score:.4f}  {label}"
                )
    for k in (3, 1):
        top = compare_rankings(pairs, vectors, k=k)
        print(f"   Macro averages over {top.query_count} queries at k={k}:")
        for macro in (top.lexical, top.dense):
            print(
                f"     {macro.method:<18} hit@{k} {macro.hit_rate:.3f}  "
                f"precision@{k} {macro.precision:.3f}  recall@{k} {macro.recall:.3f}"
            )
    print("   With 2 candidates and k=3 every list is returned, so hit@3 and recall@3 are")
    print("   always 1 and precision@3 always 0.5: those numbers carry no information here.")
    _print_misleading(compare_rankings(pairs, vectors, k=1), vectors, pairs)
    print("   This is a fixture experiment on hand-written vectors, not a benchmark. The")
    print("   vectors were written to show these effects, so they cannot show which method")
    print("   is better. A high score is never proof that two merchants are the same.")


def _print_misleading(
    result: ExperimentResult, vectors: VectorFixture, pairs: Sequence[MerchantPair]
) -> None:
    print("   Misleading top-1 results (rank 1 is labeled NO MATCH):")
    texts = {p.query_id: p.query_text for p in pairs} | {
        p.candidate_id: p.candidate_text for p in pairs
    }
    for comparison in result.comparisons:
        for outcome in (comparison.lexical, comparison.dense):
            top = outcome.ranked[0]
            if top.is_match:
                continue
            print(
                f"     {comparison.query_id} {outcome.method}: {top.candidate_id} "
                f"{top.candidate_text!r} score {top.score:.4f}, label NO MATCH"
            )
            print(f"       why: {_trace(comparison, outcome, vectors, texts)}")
    print("   Relevant alias with no shared words:")
    for comparison in result.comparisons:
        for positive in comparison.positive_ids:
            if lexical_overlap(comparison.query_text, texts[positive]) == 0.0:
                dense = cosine_similarity(
                    vectors.vectors[comparison.query_id], vectors.vectors[positive]
                )
                print(
                    f"     {comparison.query_id} {comparison.query_text!r} vs {positive} "
                    f"{texts[positive]!r}: lexical 0.0000, illustrative_dense {dense:.4f}"
                )


def _trace(
    comparison: QueryComparison,
    outcome: MethodOutcome,
    vectors: VectorFixture,
    texts: dict[str, str],
) -> str:
    top = outcome.ranked[0]
    if outcome.method == "lexical":
        shared = sorted(lexical_tokens(comparison.query_text) & lexical_tokens(top.candidate_text))
        return f"shares the words {shared} with the query"
    query_vector = _vec(vectors.vectors[comparison.query_id])
    return (
        f"its vector {_vec(vectors.vectors[top.candidate_id])} points almost the same way as "
        f"the query vector {query_vector}: same kind of business, different merchant"
    )


def _print_metrics(title: str, labels: Sequence[bool], predictions: Sequence[bool]) -> None:
    m = classification_metrics(labels, predictions)
    print(
        f"   {title}: TP={m.tp} FP={m.fp} TN={m.tn} FN={m.fn} | precision "
        f"{format_ratio(m.precision)} recall {format_ratio(m.recall)} accuracy "
        f"{format_ratio(m.accuracy)} (n={m.total})"
    )


def _outcome_name(label: bool, predicted: bool) -> str:
    if label:
        return "TP" if predicted else "FN (a real alias the rule missed)"
    return "FP" if predicted else "TN"


def _yes_no(value: bool) -> str:
    return "match" if value else "no"


def _pool_sizes(result: ExperimentResult) -> str:
    sizes = sorted({c.pool_size for c in result.comparisons})
    return " or ".join(str(s) for s in sizes)


def _effective_ks(result: ExperimentResult) -> str:
    sizes = sorted({c.effective_k for c in result.comparisons})
    return " or ".join(str(s) for s in sizes)


def _vec(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{v:.4f}" if v % 1 else f"{v:g}" for v in values) + "]"


def _print_matrix(title: str, matrix: np.ndarray) -> None:
    print(f"   {title}:")
    for index, row in enumerate(matrix):
        cells = "  ".join(f"{value:7.4f}" for value in row)
        print(f"     {ATTENTION_POSITIONS[index]:<7} [{cells}]")


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
