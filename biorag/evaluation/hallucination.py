"""
NLI-based Faithfulness and Hallucination Detection

Novel contribution: Uses a cross-encoder Natural Language Inference model
to check whether LLM responses are entailed by the retrieved evidence,
rather than relying on simple word overlap. Also checks citation faithfulness
— whether the response correctly uses information from retrieved documents.
"""

import numpy as np
import re
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NLIFaithfulnessChecker:
    """
    Uses a cross-encoder NLI model to verify that LLM responses are
    faithfully grounded in retrieved evidence.

    Three-class NLI: entailment, neutral, contradiction
    - Entailment: response claim is supported by evidence
    - Neutral: response claim is not addressed by evidence
    - Contradiction: response claim conflicts with evidence
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        device: str = "cuda",
        batch_size: int = 16,
    ):
        """
        Args:
            model_name: HuggingFace cross-encoder model for NLI
            device: 'cuda' or 'cpu'
            batch_size: Batch size for inference
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        """Lazy-load the NLI model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading NLI model: {self.model_name}")
            self._model = CrossEncoder(
                self.model_name, max_length=512, device=self.device
            )
        return self._model

    def _split_into_claims(self, response: str) -> List[str]:
        """
        Split LLM response into individual claims/sentences.

        Args:
            response: Full LLM response text

        Returns:
            List of claim strings
        """
        # Split on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", response)

        claims = []
        for sent in sentences:
            sent = sent.strip()
            # Filter out very short or non-substantive sentences
            if len(sent) > 20 and not sent.startswith(("Note:", "Disclaimer:")):
                claims.append(sent)

        return claims

    def _build_evidence_text(self, retrieved_docs: List[Dict]) -> str:
        """Combine retrieved documents into a single evidence string."""
        evidence_parts = []
        for doc in retrieved_docs:
            text = doc.get("text", "")
            if text:
                evidence_parts.append(text[:500])  # Truncate long docs
        return " ".join(evidence_parts)

    def check_faithfulness(self, response: str, retrieved_docs: List[Dict]) -> Dict:
        """
        Check faithfulness of response against retrieved evidence using NLI.

        Args:
            response: LLM-generated response
            retrieved_docs: Retrieved knowledge documents

        Returns:
            Dict with:
                - faithfulness_score: float 0-1 (proportion of entailed claims)
                - contradiction_score: float 0-1 (proportion of contradicted claims)
                - claim_results: per-claim NLI results
                - summary: human-readable summary
        """
        claims = self._split_into_claims(response)

        if not claims:
            return {
                "faithfulness_score": 0.0,
                "contradiction_score": 0.0,
                "neutral_score": 0.0,
                "claim_results": [],
                "num_claims": 0,
                "summary": "No substantive claims found in response",
            }

        evidence = self._build_evidence_text(retrieved_docs)

        if not evidence:
            return {
                "faithfulness_score": 0.0,
                "contradiction_score": 0.0,
                "neutral_score": 1.0,
                "claim_results": [],
                "num_claims": len(claims),
                "summary": "No evidence available for verification",
            }

        # Build NLI pairs: (evidence, claim)
        pairs = [(evidence, claim) for claim in claims]

        # Run NLI inference
        # Labels: 0=contradiction, 1=entailment, 2=neutral
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )

        # Parse results
        claim_results = []
        entailed_count = 0
        contradicted_count = 0
        neutral_count = 0

        for claim, score in zip(claims, scores):
            if hasattr(score, "__len__"):
                # Multi-class output: [contradiction, entailment, neutral]
                label_idx = np.argmax(score)
                labels = ["contradiction", "entailment", "neutral"]
                label = labels[label_idx]
                confidence = float(score[label_idx])
            else:
                # Binary output
                label = "entailment" if score > 0.5 else "not_entailed"
                confidence = float(score) if score > 0.5 else float(1 - score)

            claim_results.append(
                {
                    "claim": claim,
                    "label": label,
                    "confidence": confidence,
                    "scores": (
                        score.tolist() if hasattr(score, "tolist") else float(score)
                    ),
                }
            )

            if label == "entailment":
                entailed_count += 1
            elif label == "contradiction":
                contradicted_count += 1
            else:
                neutral_count += 1

        total = len(claims)
        faithfulness_score = entailed_count / total
        contradiction_score = contradicted_count / total
        neutral_score = neutral_count / total

        return {
            "faithfulness_score": float(faithfulness_score),
            "contradiction_score": float(contradiction_score),
            "neutral_score": float(neutral_score),
            "num_claims": total,
            "num_entailed": entailed_count,
            "num_contradicted": contradicted_count,
            "num_neutral": neutral_count,
            "claim_results": claim_results,
            "summary": (
                f"{entailed_count}/{total} claims entailed, "
                f"{contradicted_count}/{total} contradicted, "
                f"{neutral_count}/{total} neutral"
            ),
        }


class CitationFaithfulnessChecker:
    """
    Checks whether the response correctly attributes information to
    the right retrieved documents. Verifies that when the response
    references a source, the claim actually comes from that source.
    """

    def __init__(self, nli_checker: Optional[NLIFaithfulnessChecker] = None):
        self.nli_checker = nli_checker

    def check_citation_accuracy(
        self, response: str, retrieved_docs: List[Dict]
    ) -> Dict:
        """
        Check if response citations match their source documents.

        Args:
            response: LLM response with potential citations
            retrieved_docs: Retrieved documents

        Returns:
            Dict with citation accuracy metrics
        """
        # Extract citation references from response
        citations = self._extract_citations(response)

        if not citations:
            return {
                "citation_accuracy": None,
                "num_citations": 0,
                "verified_citations": 0,
                "incorrect_citations": 0,
                "details": [],
                "summary": "No citations found in response",
            }

        # Build PMID/index to document mapping
        doc_map = {}
        for i, doc in enumerate(retrieved_docs):
            pmid = doc.get("pmid", "")
            if pmid:
                doc_map[pmid] = doc
            doc_map[str(i + 1)] = doc  # Also map by index [1], [2], etc.

        # Verify each citation
        details = []
        verified = 0
        incorrect = 0

        for citation in citations:
            ref_id = citation["reference"]
            claim = citation["claim"]

            source_doc = doc_map.get(ref_id)

            if source_doc is None:
                details.append(
                    {
                        "claim": claim,
                        "reference": ref_id,
                        "status": "unverifiable",
                        "reason": "Referenced document not found",
                    }
                )
                continue

            # Check if claim is supported by the specific document
            if self.nli_checker:
                result = self.nli_checker.check_faithfulness(claim, [source_doc])
                is_faithful = result["faithfulness_score"] > 0.5

                details.append(
                    {
                        "claim": claim,
                        "reference": ref_id,
                        "status": "verified" if is_faithful else "incorrect",
                        "faithfulness": result["faithfulness_score"],
                    }
                )

                if is_faithful:
                    verified += 1
                else:
                    incorrect += 1
            else:
                # Fallback: word overlap check
                doc_text = source_doc.get("text", "").lower()
                claim_words = set(claim.lower().split())
                doc_words = set(doc_text.split())
                overlap = len(claim_words & doc_words) / max(len(claim_words), 1)

                is_match = overlap > 0.3
                details.append(
                    {
                        "claim": claim,
                        "reference": ref_id,
                        "status": "verified" if is_match else "weak_match",
                        "word_overlap": overlap,
                    }
                )

                if is_match:
                    verified += 1

        total = len(citations)
        accuracy = verified / total if total > 0 else 0.0

        return {
            "citation_accuracy": float(accuracy),
            "num_citations": total,
            "verified_citations": verified,
            "incorrect_citations": incorrect,
            "details": details,
            "summary": f"{verified}/{total} citations verified",
        }

    def _extract_citations(self, response: str) -> List[Dict]:
        """Extract citation references from response text."""
        citations = []

        # Pattern: [N] or (PMID: NNNNNNN) followed by a claim
        patterns = [
            # [1] Some claim about...
            r"\[(\d+)\]\s*([^.\n]+\.)",
            # (PMID: 12345678) Some claim...
            r"\(PMID:\s*(\d+)\)\s*([^.\n]+\.)",
            # According to [1], ...
            r"(?:according to|as shown in|as described in)\s*\[(\d+)\][,\s]*([^.\n]+\.)",
        ]

        for pattern in patterns:
            matches = re.finditer(pattern, response, re.IGNORECASE)
            for match in matches:
                citations.append(
                    {"reference": match.group(1), "claim": match.group(2).strip()}
                )

        return citations


class ClinicalAccuracyScorer:
    """
    Scores response accuracy against established clinical guidelines.
    Uses predefined clinical knowledge to verify claims about sensor readings.
    """

    # Clinical guidelines for sensor interpretation
    CLINICAL_GUIDELINES = {
        "ecg": {
            "normal_hr": (60, 100, "BPM"),
            "tachycardia": (100, 300, "BPM"),
            "bradycardia": (0, 60, "BPM"),
            "normal_hrv_sdnn": (0.050, 0.200, "s"),
            "low_hrv": (0, 0.050, "s"),
        },
        "impedance": {
            "normal_hydration_impedance": (400, 550, "Ohms"),
            "dehydration_impedance": (550, 1000, "Ohms"),
            "overhydration_impedance": (200, 400, "Ohms"),
            "normal_temperature": (36.1, 37.2, "C"),
            "fever": (37.5, 42, "C"),
            "hypothermia": (30, 35.5, "C"),
        },
        "ppg": {
            "normal_pulse": (60, 100, "BPM"),
            "low_perfusion": (0, 0.5, "index"),
        },
    }

    def score_clinical_accuracy(
        self, response: str, sensor_features: Dict, sensor_type: str
    ) -> Dict:
        """
        Score how clinically accurate the response is.

        Checks:
        1. Are numerical values in the response consistent with sensor data?
        2. Are clinical interpretations consistent with guidelines?
        3. Are any dangerous misinterpretations present?

        Returns:
            Dict with clinical accuracy metrics
        """
        checks = []

        # Extract numerical claims from response
        num_claims = self._extract_numerical_claims(response)

        # Check against actual sensor data
        for claim in num_claims:
            verification = self._verify_against_features(
                claim, sensor_features, sensor_type
            )
            checks.append(verification)

        # Check clinical interpretation correctness
        interpretation_check = self._check_clinical_interpretation(
            response, sensor_features, sensor_type
        )

        correct_checks = sum(1 for c in checks if c["correct"])
        total_checks = len(checks)

        return {
            "clinical_accuracy": (
                correct_checks / total_checks if total_checks > 0 else None
            ),
            "num_checks": total_checks,
            "correct_checks": correct_checks,
            "numerical_verification": checks,
            "interpretation": interpretation_check,
            "summary": (
                f"{correct_checks}/{total_checks} numerical claims verified"
                if total_checks > 0
                else "No verifiable numerical claims found"
            ),
        }

    def _extract_numerical_claims(self, response: str) -> List[Dict]:
        """Extract numerical claims from response."""
        claims = []

        patterns = [
            (r"heart rate[:\s]+(\d+\.?\d*)\s*(?:BPM|bpm)", "mean_hr"),
            (r"(\d+\.?\d*)\s*(?:BPM|bpm)", "mean_hr"),
            (r"impedance[:\s]+(\d+\.?\d*)\s*(?:Ω|ohm|Ohm)", "mean_impedance"),
            (r"(\d+\.?\d*)\s*(?:Ω|ohm|Ohm)", "mean_impedance"),
            (r"temperature[:\s]+(\d+\.?\d*)\s*(?:°C|C|celsius)", "mean_temperature"),
            (r"(\d+\.?\d*)\s*(?:°C)", "mean_temperature"),
            (r"SDNN[:\s=]+(\d+\.?\d*)", "sdnn"),
            (r"RMSSD[:\s=]+(\d+\.?\d*)", "rmssd"),
        ]

        for pattern, feature_name in patterns:
            matches = re.finditer(pattern, response, re.IGNORECASE)
            for match in matches:
                claims.append(
                    {
                        "value": float(match.group(1)),
                        "feature": feature_name,
                        "text": match.group(0),
                    }
                )

        return claims

    def _verify_against_features(
        self, claim: Dict, sensor_features: Dict, sensor_type: str
    ) -> Dict:
        """Verify a numerical claim against actual sensor features."""
        feature_name = claim["feature"]
        claimed_value = claim["value"]
        actual_value = sensor_features.get(feature_name)

        if actual_value is None:
            return {
                "claim": claim["text"],
                "correct": True,  # Cannot verify, assume ok
                "reason": "Feature not in sensor data",
            }

        # Allow 10% tolerance
        tolerance = abs(actual_value) * 0.10

        is_correct = abs(claimed_value - actual_value) <= max(tolerance, 1.0)

        return {
            "claim": claim["text"],
            "claimed_value": claimed_value,
            "actual_value": actual_value,
            "correct": is_correct,
            "difference": abs(claimed_value - actual_value),
            "reason": "Within tolerance" if is_correct else "Value mismatch",
        }

    def _check_clinical_interpretation(
        self, response: str, sensor_features: Dict, sensor_type: str
    ) -> Dict:
        """Check if clinical interpretation matches guidelines."""
        response_lower = response.lower()

        issues = []
        correct_interpretations = []

        if sensor_type == "impedance":
            mean_imp = sensor_features.get("mean_impedance")
            mean_temp = sensor_features.get("mean_temperature")

            if mean_imp is not None:
                if mean_imp > 550:
                    # Should mention dehydration
                    if (
                        "dehydrat" in response_lower
                        or "low hydration" in response_lower
                    ):
                        correct_interpretations.append(
                            "Correctly identified dehydration"
                        )
                    elif "normal" in response_lower and "hydrat" in response_lower:
                        issues.append("Missed dehydration indicator (high impedance)")
                elif mean_imp < 400:
                    if "overhydrat" in response_lower or "fluid" in response_lower:
                        correct_interpretations.append(
                            "Correctly identified overhydration"
                        )
                    elif "dehydrat" in response_lower:
                        issues.append(
                            "Incorrectly suggested dehydration for low impedance"
                        )

            if mean_temp is not None:
                if (
                    mean_temp > 37.5
                    and "fever" not in response_lower
                    and "elevat" not in response_lower
                ):
                    issues.append("Missed elevated temperature")
                elif mean_temp < 35.5 and "hypotherm" not in response_lower:
                    issues.append("Missed hypothermia indicator")

        elif sensor_type == "ecg":
            mean_hr = sensor_features.get("mean_hr")
            if mean_hr is not None:
                if mean_hr > 100 and "tachycardia" not in response_lower:
                    issues.append("Missed tachycardia")
                elif mean_hr < 60 and "bradycardia" not in response_lower:
                    issues.append("Missed bradycardia")

        return {
            "correct_interpretations": correct_interpretations,
            "issues": issues,
            "interpretation_score": (
                len(correct_interpretations)
                / max(len(correct_interpretations) + len(issues), 1)
            ),
        }
