"""
Reasoning Quality Assessment for RAG-enhanced Biomedical Responses

Evaluates the quality of LLM reasoning by checking:
1. Logical structure (claim → evidence → conclusion)
2. Evidence utilization (does the response use retrieved knowledge?)
3. Reasoning depth (surface-level vs. mechanistic explanation)
4. Clinical relevance (are conclusions clinically meaningful?)
"""

import re
import numpy as np
from typing import Dict, List, Optional
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Medical reasoning indicators
REASONING_MARKERS = {
    "causal": [
        "because",
        "due to",
        "caused by",
        "results in",
        "leads to",
        "as a result",
        "consequently",
        "therefore",
        "thus",
        "hence",
        "this indicates",
        "this suggests",
        "consistent with",
    ],
    "evidence_reference": [
        "according to",
        "studies show",
        "research indicates",
        "literature suggests",
        "evidence shows",
        "as reported",
        "based on",
        "supported by",
        "documented in",
        "PMID",
    ],
    "uncertainty": [
        "may",
        "might",
        "could",
        "possibly",
        "potentially",
        "likely",
        "unlikely",
        "uncertain",
        "unclear",
        "ambiguous",
        "further investigation",
        "additional testing",
    ],
    "mechanistic": [
        "mechanism",
        "pathway",
        "receptor",
        "channel",
        "signal",
        "autonomic",
        "sympathetic",
        "parasympathetic",
        "metabolic",
        "physiological",
        "cellular",
        "molecular",
        "homeostasis",
    ],
    "clinical": [
        "diagnosis",
        "prognosis",
        "treatment",
        "intervention",
        "monitoring",
        "assessment",
        "clinical",
        "patient",
        "symptom",
        "condition",
        "disorder",
        "disease",
    ],
}


class ReasoningQualityScorer:
    """
    Scores the quality of biomedical reasoning in LLM responses.
    """

    def __init__(self, reasoning_markers: Optional[Dict] = None):
        self.markers = reasoning_markers or REASONING_MARKERS

    def score(
        self,
        response: str,
        retrieved_docs: List[Dict],
        sensor_features: Dict,
        sensor_type: str,
    ) -> Dict:
        """
        Comprehensive reasoning quality assessment.

        Returns:
            Dict with multiple quality dimensions and overall score
        """
        structure_score = self._score_logical_structure(response)
        evidence_score = self._score_evidence_utilization(response, retrieved_docs)
        depth_score = self._score_reasoning_depth(response)
        relevance_score = self._score_clinical_relevance(response, sensor_type)
        coherence_score = self._score_coherence(response)

        # Weighted overall score
        weights = {
            "structure": 0.20,
            "evidence": 0.25,
            "depth": 0.20,
            "relevance": 0.20,
            "coherence": 0.15,
        }

        overall = (
            weights["structure"] * structure_score["score"]
            + weights["evidence"] * evidence_score["score"]
            + weights["depth"] * depth_score["score"]
            + weights["relevance"] * relevance_score["score"]
            + weights["coherence"] * coherence_score["score"]
        )

        return {
            "overall_score": float(overall),
            "structure": structure_score,
            "evidence_utilization": evidence_score,
            "reasoning_depth": depth_score,
            "clinical_relevance": relevance_score,
            "coherence": coherence_score,
            "weights": weights,
        }

    def _score_logical_structure(self, response: str) -> Dict:
        """
        Score the logical structure of the response.
        Looks for: observation → reasoning → conclusion pattern.
        """
        sentences = [
            s.strip() for s in re.split(r"[.!?]+", response) if len(s.strip()) > 10
        ]

        if not sentences:
            return {"score": 0.0, "details": "No sentences found"}

        # Check for structural elements
        has_observation = False
        has_reasoning = False
        has_conclusion = False

        response_lower = response.lower()

        # Observation markers (data description)
        observation_markers = [
            "reading",
            "measurement",
            "data shows",
            "values indicate",
            "recorded",
            "observed",
            "sensor",
            "BPM",
            "Hz",
            "Ohm",
        ]
        has_observation = any(m.lower() in response_lower for m in observation_markers)

        # Reasoning markers (causal language)
        has_reasoning = any(m in response_lower for m in self.markers["causal"])

        # Conclusion markers
        conclusion_markers = [
            "therefore",
            "in conclusion",
            "overall",
            "in summary",
            "this suggests",
            "the assessment",
            "recommendation",
        ]
        has_conclusion = any(m in response_lower for m in conclusion_markers)

        components = sum([has_observation, has_reasoning, has_conclusion])
        score = components / 3.0

        return {
            "score": float(score),
            "has_observation": has_observation,
            "has_reasoning": has_reasoning,
            "has_conclusion": has_conclusion,
            "num_sentences": len(sentences),
        }

    def _score_evidence_utilization(
        self, response: str, retrieved_docs: List[Dict]
    ) -> Dict:
        """
        Score how well the response uses retrieved evidence.
        """
        if not retrieved_docs:
            return {"score": 0.5, "details": "No retrieved docs to check against"}

        response_lower = response.lower()

        # Check for explicit evidence references
        evidence_refs = sum(
            1 for m in self.markers["evidence_reference"] if m in response_lower
        )

        # Check for content from retrieved docs appearing in response
        doc_content_used = 0
        for doc in retrieved_docs:
            doc_text = doc.get("text", "").lower()
            # Extract key terms from document (non-stopword terms > 5 chars)
            doc_terms = set(w for w in doc_text.split() if len(w) > 5 and w.isalpha())
            response_terms = set(
                w for w in response_lower.split() if len(w) > 5 and w.isalpha()
            )

            # Check for meaningful overlap
            overlap = len(doc_terms & response_terms)
            if overlap >= 3:
                doc_content_used += 1

        # Check for PMID citations
        pmid_citations = len(re.findall(r"PMID[:\s]*\d+", response, re.IGNORECASE))

        # Score components
        ref_score = min(evidence_refs / 3.0, 1.0)
        content_score = doc_content_used / max(len(retrieved_docs), 1)
        citation_score = min(pmid_citations / 2.0, 1.0)

        overall = 0.4 * ref_score + 0.4 * content_score + 0.2 * citation_score

        return {
            "score": float(overall),
            "evidence_references": evidence_refs,
            "docs_content_used": doc_content_used,
            "total_docs": len(retrieved_docs),
            "pmid_citations": pmid_citations,
        }

    def _score_reasoning_depth(self, response: str) -> Dict:
        """
        Score reasoning depth: surface-level vs. mechanistic explanation.
        """
        response_lower = response.lower()

        # Count marker categories present
        category_counts = {}
        for category, markers in self.markers.items():
            count = sum(1 for m in markers if m in response_lower)
            category_counts[category] = count

        # Mechanistic depth
        mechanistic_count = category_counts.get("mechanistic", 0)
        causal_count = category_counts.get("causal", 0)
        uncertainty_count = category_counts.get("uncertainty", 0)

        # Depth indicators
        has_mechanistic = mechanistic_count >= 2
        has_causal = causal_count >= 2
        has_uncertainty = uncertainty_count >= 1  # Acknowledging uncertainty is good

        # Word count (longer, more detailed responses tend to be deeper)
        word_count = len(response.split())
        length_factor = min(word_count / 150.0, 1.0)

        depth_score = (
            0.30 * (1.0 if has_mechanistic else 0.0)
            + 0.30 * (1.0 if has_causal else 0.0)
            + 0.15 * (1.0 if has_uncertainty else 0.0)
            + 0.25 * length_factor
        )

        # Determine depth level
        if has_mechanistic and has_causal:
            depth_level = "deep"
        elif has_causal:
            depth_level = "moderate"
        else:
            depth_level = "surface"

        return {
            "score": float(depth_score),
            "depth_level": depth_level,
            "mechanistic_terms": mechanistic_count,
            "causal_terms": causal_count,
            "uncertainty_terms": uncertainty_count,
            "word_count": word_count,
            "category_counts": category_counts,
        }

    def _score_clinical_relevance(self, response: str, sensor_type: str) -> Dict:
        """Score clinical relevance of the response."""
        response_lower = response.lower()

        clinical_count = sum(1 for m in self.markers["clinical"] if m in response_lower)

        # Sensor-specific clinical terms
        sensor_clinical_terms = {
            "ecg": [
                "arrhythmia",
                "sinus rhythm",
                "atrial fibrillation",
                "ventricular",
                "st segment",
                "qrs complex",
                "p wave",
                "cardiac",
                "myocardial",
            ],
            "ppg": [
                "perfusion",
                "oxygen saturation",
                "spo2",
                "peripheral",
                "vascular",
                "blood flow",
                "pulse wave",
            ],
            "impedance": [
                "hydration",
                "body composition",
                "fluid balance",
                "tissue conductivity",
                "dehydration",
                "edema",
                "electrolyte",
                "intracellular",
                "extracellular",
            ],
        }

        specific_terms = sensor_clinical_terms.get(sensor_type, [])
        specific_count = sum(1 for t in specific_terms if t in response_lower)

        # Actionability — does the response suggest next steps?
        actionable_markers = [
            "recommend",
            "suggest",
            "should",
            "consider",
            "monitor",
            "follow-up",
            "further",
            "consult",
        ]
        actionable_count = sum(1 for m in actionable_markers if m in response_lower)

        general_score = min(clinical_count / 4.0, 1.0)
        specific_score = min(specific_count / 3.0, 1.0)
        actionable_score = min(actionable_count / 2.0, 1.0)

        overall = 0.3 * general_score + 0.4 * specific_score + 0.3 * actionable_score

        return {
            "score": float(overall),
            "clinical_terms": clinical_count,
            "sensor_specific_terms": specific_count,
            "actionable_suggestions": actionable_count,
        }

    def _score_coherence(self, response: str) -> Dict:
        """Score the coherence and readability of the response."""
        sentences = [
            s.strip() for s in re.split(r"[.!?]+", response) if len(s.strip()) > 10
        ]

        if len(sentences) < 2:
            return {"score": 0.5, "details": "Too few sentences to assess"}

        # Check for transition words between sentences
        transition_words = [
            "however",
            "moreover",
            "furthermore",
            "additionally",
            "in contrast",
            "similarly",
            "conversely",
            "meanwhile",
            "specifically",
            "notably",
            "importantly",
        ]

        response_lower = response.lower()
        transitions = sum(1 for t in transition_words if t in response_lower)

        # Check for repetition (bad coherence signal)
        words = [w.lower() for w in response.split() if len(w) > 4]
        word_freq = Counter(words)
        most_common_freq = word_freq.most_common(1)[0][1] if word_freq else 0
        repetition_ratio = most_common_freq / max(len(words), 1)

        # Score
        transition_score = min(transitions / 3.0, 1.0)
        repetition_penalty = max(0, 1.0 - repetition_ratio * 5)
        length_ok = 1.0 if 3 <= len(sentences) <= 20 else 0.5

        score = 0.4 * transition_score + 0.3 * repetition_penalty + 0.3 * length_ok

        return {
            "score": float(score),
            "transitions": transitions,
            "repetition_ratio": float(repetition_ratio),
            "num_sentences": len(sentences),
        }


def evaluate_reasoning_quality(
    results: List[Dict], scorer: Optional[ReasoningQualityScorer] = None
) -> Dict:
    """
    Evaluate reasoning quality across multiple pipeline results.

    Args:
        results: List of pipeline result dicts
        scorer: ReasoningQualityScorer instance

    Returns:
        Aggregated reasoning quality metrics
    """
    if scorer is None:
        scorer = ReasoningQualityScorer()

    scores = []
    for result in results:
        score = scorer.score(
            response=result["response"],
            retrieved_docs=result.get("retrieved_docs", []),
            sensor_features=result.get("sensor_features", {}),
            sensor_type=result.get("sensor_type", "unknown"),
        )
        scores.append(score)

    if not scores:
        return {"overall": 0.0}

    # Aggregate
    overall_scores = [s["overall_score"] for s in scores]
    structure_scores = [s["structure"]["score"] for s in scores]
    evidence_scores = [s["evidence_utilization"]["score"] for s in scores]
    depth_scores = [s["reasoning_depth"]["score"] for s in scores]
    relevance_scores = [s["clinical_relevance"]["score"] for s in scores]
    coherence_scores = [s["coherence"]["score"] for s in scores]

    depth_levels = Counter(s["reasoning_depth"]["depth_level"] for s in scores)

    return {
        "overall": {
            "mean": float(np.mean(overall_scores)),
            "std": float(np.std(overall_scores)),
            "min": float(np.min(overall_scores)),
            "max": float(np.max(overall_scores)),
        },
        "structure": {
            "mean": float(np.mean(structure_scores)),
            "std": float(np.std(structure_scores)),
        },
        "evidence_utilization": {
            "mean": float(np.mean(evidence_scores)),
            "std": float(np.std(evidence_scores)),
        },
        "reasoning_depth": {
            "mean": float(np.mean(depth_scores)),
            "std": float(np.std(depth_scores)),
            "level_distribution": dict(depth_levels),
        },
        "clinical_relevance": {
            "mean": float(np.mean(relevance_scores)),
            "std": float(np.std(relevance_scores)),
        },
        "coherence": {
            "mean": float(np.mean(coherence_scores)),
            "std": float(np.std(coherence_scores)),
        },
        "per_sample": scores,
    }
