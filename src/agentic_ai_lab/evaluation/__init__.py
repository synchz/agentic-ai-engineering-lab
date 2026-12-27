"""Week 08: offline RAG evaluation and a deterministic release gate.

- `dataset.py`: the versioned `EvaluationCase` dataset, its deterministic group split,
  label validation against the corpus and the frozen holdout manifest.
- `retrieval_metrics.py`: Recall@k, Precision@k, MRR, hit rate@k and nDCG@k with explicit
  numerators, denominators and empty-set rules (standard library only).
- `answer_metrics.py`: citation re-validation, abstention, exact facts and the failure
  taxonomy. Provenance checks; not semantic entailment.
- `rag_runner.py`: baseline versus candidate over the released Week 07 pipeline, with
  fingerprints, safe per-case rows, log scans and measured local timings.
- `release_gate.py`: the versioned gate configuration and the pure gate function.

No module here calls a network, a model, a judge or a paid service.
"""

from agentic_ai_lab.evaluation.dataset import (
    DatasetError,
    EvaluationCase,
    FrozenDataset,
    load_dataset,
    load_frozen_dataset,
)
from agentic_ai_lab.evaluation.rag_runner import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    EvalConfig,
    EvaluationHarness,
    EvaluationRun,
    RunnerError,
    build_harness,
)
from agentic_ai_lab.evaluation.release_gate import GateConfig, GateResult, evaluate_gate
from agentic_ai_lab.evaluation.retrieval_metrics import score_case

__all__ = [
    "BASELINE_CONFIG",
    "CANDIDATE_CONFIG",
    "DatasetError",
    "EvalConfig",
    "EvaluationCase",
    "EvaluationHarness",
    "EvaluationRun",
    "FrozenDataset",
    "GateConfig",
    "GateResult",
    "RunnerError",
    "build_harness",
    "evaluate_gate",
    "load_dataset",
    "load_frozen_dataset",
    "score_case",
]
