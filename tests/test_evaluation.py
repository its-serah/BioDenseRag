"""Tests for NLI faithfulness, clinical accuracy, and reasoning quality modules."""

import pytest
from biorag.evaluation.hallucination import (
    ClinicalAccuracyScorer,
    CitationFaithfulnessChecker,
)
from biorag.evaluation.reasoning import ReasoningQualityScorer


class TestClinicalAccuracyScorer:
    def setup_method(self):
        self.scorer = ClinicalAccuracyScorer()

    def test_correct_impedance_values_pass(self):
        features = {"mean_impedance": 650.0, "mean_temperature": 37.2}
        response = "The impedance reading of 650 Ohms suggests dehydration."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        assert result["correct_checks"] >= 1

    def test_wrong_values_flagged(self):
        features = {"mean_impedance": 650.0, "mean_temperature": 37.2}
        response = "The impedance reading of 400 Ohms is normal."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        # The claimed 400 doesn't match actual 650
        wrong = [c for c in result["numerical_verification"] if not c["correct"]]
        assert len(wrong) >= 1

    def test_dehydration_interpretation_correct(self):
        features = {"mean_impedance": 700.0, "mean_temperature": 37.5}
        response = "High impedance indicates dehydration and reduced hydration status."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        interp = result["interpretation"]
        assert len(interp["correct_interpretations"]) > 0

    def test_wrong_interpretation_flagged(self):
        features = {"mean_impedance": 700.0, "mean_temperature": 37.5}
        response = "Normal hydration levels detected. Everything looks fine."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        interp = result["interpretation"]
        assert len(interp["issues"]) > 0

    def test_no_numerical_claims_handled(self):
        features = {"mean_impedance": 500.0}
        response = "The patient appears to be in good health."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        assert result["num_checks"] == 0
        assert result["clinical_accuracy"] is None

    def test_ecg_tachycardia_detection(self):
        features = {"mean_hr": 120.0}
        response = "The heart rate is elevated. This could indicate tachycardia."
        result = self.scorer.score_clinical_accuracy(response, features, "ecg")
        interp = result["interpretation"]
        assert len(interp["issues"]) == 0  # Correctly mentions tachycardia

    def test_ecg_missed_tachycardia_flagged(self):
        features = {"mean_hr": 120.0}
        response = "The heart rate appears normal and healthy."
        result = self.scorer.score_clinical_accuracy(response, features, "ecg")
        interp = result["interpretation"]
        assert len(interp["issues"]) > 0

    def test_result_has_required_keys(self):
        features = {"mean_impedance": 500.0}
        response = "Impedance is 500 Ohms."
        result = self.scorer.score_clinical_accuracy(response, features, "impedance")
        for key in [
            "clinical_accuracy",
            "num_checks",
            "numerical_verification",
            "interpretation",
            "summary",
        ]:
            assert key in result


class TestCitationFaithfulnessChecker:
    def setup_method(self):
        self.checker = CitationFaithfulnessChecker(nli_checker=None)

    def test_no_citations_handled(self):
        response = "The patient is dehydrated based on high impedance."
        docs = [{"text": "Some document", "pmid": "123"}]
        result = self.checker.check_citation_accuracy(response, docs)
        assert result["num_citations"] == 0

    def test_indexed_citations_extracted(self):
        response = (
            "[1] High impedance indicates dehydration. [2] Temperature is normal."
        )
        docs = [
            {"text": "High impedance dehydration fluid loss", "pmid": "111"},
            {"text": "Normal temperature thermoregulation healthy", "pmid": "222"},
        ]
        result = self.checker.check_citation_accuracy(response, docs)
        assert result["num_citations"] >= 1

    def test_pmid_citations_extracted(self):
        response = "(PMID: 12345) Dehydration increases bioimpedance values."
        docs = [{"text": "Dehydration increases bioimpedance", "pmid": "12345"}]
        result = self.checker.check_citation_accuracy(response, docs)
        assert result["num_citations"] >= 1


class TestReasoningQualityScorer:
    def setup_method(self):
        self.scorer = ReasoningQualityScorer()

    def test_high_quality_response_scores_well(self):
        response = (
            "The sensor readings show an impedance of 650 Ohms, which is above "
            "the normal range. This is because dehydration reduces tissue water "
            "content, leading to increased electrical resistance. According to "
            "studies, impedance above 550 Ohms is consistent with fluid deficit. "
            "The autonomic nervous system responds by increasing sympathetic tone. "
            "Therefore, the assessment suggests moderate dehydration. "
            "I recommend monitoring fluid intake and reassessing in 2 hours."
        )
        features = {"mean_impedance": 650.0, "mean_temperature": 37.2}
        docs = [{"text": "Impedance above 550 dehydration fluid deficit"}]
        result = self.scorer.score(response, docs, features, "impedance")
        assert result["overall_score"] > 0.3
        assert result["reasoning_depth"]["depth_level"] in ("moderate", "deep")

    def test_shallow_response_scores_lower(self):
        response = "The readings look abnormal."
        features = {"mean_impedance": 650.0}
        result = self.scorer.score(response, [], features, "impedance")
        assert result["overall_score"] < 0.5
        assert result["reasoning_depth"]["depth_level"] == "surface"

    def test_empty_response_handled(self):
        result = self.scorer.score("", [], {}, "impedance")
        assert result["overall_score"] >= 0.0

    def test_evidence_utilization_with_docs(self):
        response = (
            "According to research, elevated impedance indicates dehydration. "
            "The bioelectrical impedance analysis confirms reduced hydration status."
        )
        docs = [
            {
                "text": "elevated impedance dehydration bioelectrical impedance analysis hydration"
            }
        ]
        result = self.scorer.score(response, docs, {}, "impedance")
        assert result["evidence_utilization"]["score"] > 0

    def test_all_score_dimensions_present(self):
        response = "Test response with some content about the analysis."
        result = self.scorer.score(response, [], {}, "ecg")
        for key in [
            "structure",
            "evidence_utilization",
            "reasoning_depth",
            "clinical_relevance",
            "coherence",
        ]:
            assert key in result
            assert "score" in result[key]
            assert 0.0 <= result[key]["score"] <= 1.0
