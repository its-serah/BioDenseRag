"""
Evaluation framework
"""

from biorag.evaluation.metrics import (
    compute_classification_metrics,
    compute_hallucination_score,
    compute_consistency_score,
    evaluate_pipeline,
)
from biorag.evaluation.reasoning import (
    ReasoningQualityScorer,
    evaluate_reasoning_quality,
)
from biorag.evaluation.hallucination import (
    NLIFaithfulnessChecker,
    CitationFaithfulnessChecker,
    ClinicalAccuracyScorer,
)

__all__ = [
    "compute_classification_metrics",
    "compute_hallucination_score",
    "compute_consistency_score",
    "evaluate_pipeline",
    "ReasoningQualityScorer",
    "evaluate_reasoning_quality",
    "NLIFaithfulnessChecker",
    "CitationFaithfulnessChecker",
    "ClinicalAccuracyScorer",
]
