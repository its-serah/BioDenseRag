"""Tests for ConfidenceEstimator and adaptive retrieval components."""

import pytest
import numpy as np
from biorag.retrieval.adaptive_retriever import (
    ConfidenceEstimator,
    HierarchicalQueryFormulator,
    AdaptiveRetriever,
)


class TestConfidenceEstimator:
    def setup_method(self):
        self.estimator = ConfidenceEstimator()

    def test_normal_impedance_high_confidence(self):
        features = {"mean_impedance": 480.0, "mean_temperature": 36.8}
        result = self.estimator.estimate(features, "impedance")
        assert result["overall_confidence"] >= 0.5
        assert not result["retrieval_recommended"]
        assert len(result["ambiguous_features"]) == 0
        assert len(result["abnormal_features"]) == 0

    def test_dehydrated_impedance_low_confidence(self):
        features = {"mean_impedance": 700.0, "mean_temperature": 37.5}
        result = self.estimator.estimate(features, "impedance")
        assert result["overall_confidence"] < 0.5
        assert result["retrieval_recommended"]

    def test_borderline_impedance_triggers_retrieval(self):
        features = {"mean_impedance": 575.0, "mean_temperature": 36.8}
        result = self.estimator.estimate(features, "impedance")
        assert result["retrieval_recommended"]
        assert len(result["ambiguous_features"]) > 0

    def test_normal_ecg_high_confidence(self):
        features = {"mean_hr": 75.0, "sdnn": 0.120, "rmssd": 0.080}
        result = self.estimator.estimate(features, "ecg")
        assert result["overall_confidence"] >= 0.5
        assert not result["retrieval_recommended"]

    def test_tachycardia_ecg_low_confidence(self):
        features = {"mean_hr": 120.0, "sdnn": 0.120, "rmssd": 0.080}
        result = self.estimator.estimate(features, "ecg")
        assert result["retrieval_recommended"]

    def test_unknown_sensor_type_always_retrieves(self):
        features = {"some_feature": 42.0}
        result = self.estimator.estimate(features, "unknown_sensor")
        assert result["retrieval_recommended"]
        assert result["overall_confidence"] == 0.0

    def test_missing_features_handled(self):
        features = {}  # No features at all
        result = self.estimator.estimate(features, "ecg")
        assert "overall_confidence" in result
        assert "retrieval_recommended" in result

    def test_none_feature_values_skipped(self):
        features = {"mean_hr": None, "sdnn": 0.120}
        result = self.estimator.estimate(features, "ecg")
        assert "overall_confidence" in result

    def test_result_has_required_keys(self):
        features = {"mean_impedance": 500.0}
        result = self.estimator.estimate(features, "impedance")
        required_keys = [
            "overall_confidence",
            "feature_confidences",
            "ambiguous_features",
            "abnormal_features",
            "retrieval_recommended",
            "reason",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"


class TestHierarchicalQueryFormulator:
    def setup_method(self):
        self.formulator = HierarchicalQueryFormulator(umls_client=None)

    def test_generates_queries_for_abnormal_features(self):
        confidence_result = {
            "abnormal_features": [
                {
                    "feature": "mean_impedance",
                    "value": 800.0,
                    "range": "abnormal_high",
                    "bounds": (700, 2000),
                }
            ],
            "ambiguous_features": [],
        }
        features = {
            "mean_impedance": 800.0,
            "mean_temperature": 37.5,
            "std_impedance": 60.0,
            "std_temperature": 0.4,
            "impedance_trend": 0.5,
            "temperature_trend": 0.01,
        }
        queries = self.formulator.formulate_queries(
            features, "impedance", confidence_result
        )
        assert len(queries) >= 1
        assert all(isinstance(q, str) for q in queries)

    def test_generates_broad_query_as_fallback(self):
        confidence_result = {
            "abnormal_features": [],
            "ambiguous_features": [],
        }
        features = {
            "mean_impedance": 500.0,
            "mean_temperature": 36.8,
            "std_impedance": 50.0,
            "std_temperature": 0.3,
            "impedance_trend": 0.01,
            "temperature_trend": 0.001,
        }
        queries = self.formulator.formulate_queries(
            features, "impedance", confidence_result
        )
        assert len(queries) >= 1

    def test_no_duplicate_queries(self):
        confidence_result = {
            "abnormal_features": [
                {
                    "feature": "mean_impedance",
                    "value": 800.0,
                    "range": "abnormal_high",
                    "bounds": (700, 2000),
                },
                {
                    "feature": "mean_impedance",
                    "value": 800.0,
                    "range": "abnormal_high",
                    "bounds": (700, 2000),
                },
            ],
            "ambiguous_features": [],
        }
        features = {
            "mean_impedance": 800.0,
            "mean_temperature": 37.5,
            "std_impedance": 60.0,
            "std_temperature": 0.4,
            "impedance_trend": 0.5,
            "temperature_trend": 0.01,
        }
        queries = self.formulator.formulate_queries(
            features, "impedance", confidence_result
        )
        assert len(queries) == len(set(queries))
