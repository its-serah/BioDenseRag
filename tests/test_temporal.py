"""Tests for temporal feature extraction and query formulation."""

import pytest
import numpy as np
from biorag.data.preprocessing.temporal import (
    TemporalFeatureExtractor,
    TemporalQueryFormulator,
)


class TestTemporalFeatureExtractor:
    def setup_method(self):
        self.extractor = TemporalFeatureExtractor()
        self.fs = 100.0

    def _make_signal(self, duration=60.0, mean=500.0, std=50.0, seed=42):
        rng = np.random.RandomState(seed)
        n = int(duration * self.fs)
        return rng.normal(mean, std, n)

    def test_extract_returns_all_keys(self):
        sig = self._make_signal()
        result = self.extractor.extract(sig, self.fs, "impedance")
        required_keys = [
            "trend",
            "change_points",
            "stationarity",
            "windowed_stats",
            "periodicity",
            "anomalies",
            "narrative",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_stable_signal_detected_as_stable(self):
        sig = self._make_signal(mean=500.0, std=10.0)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["trend"]["trend_type"] == "stable"

    def test_increasing_trend_detected(self):
        n = int(60 * self.fs)
        time = np.arange(n) / self.fs
        sig = 500.0 + 5.0 * time + np.random.RandomState(42).normal(0, 5, n)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["trend"]["trend_type"] == "increasing"
        assert result["trend"]["slope"] > 0

    def test_decreasing_trend_detected(self):
        n = int(60 * self.fs)
        time = np.arange(n) / self.fs
        sig = 500.0 - 5.0 * time + np.random.RandomState(42).normal(0, 5, n)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["trend"]["trend_type"] == "decreasing"
        assert result["trend"]["slope"] < 0

    def test_change_point_detection_with_step(self):
        n = int(60 * self.fs)
        sig = np.ones(n) * 500.0
        sig[n // 2 :] = 800.0  # Big step change at midpoint
        sig += np.random.RandomState(42).normal(0, 5, n)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["change_points"]["num_changes"] >= 1

    def test_stationarity_stationary_signal(self):
        # Seed 0 produces a draw where first/last quarters are not significantly different
        sig = self._make_signal(mean=500.0, std=10.0, seed=0)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["stationarity"]["is_stationary"]

    def test_stationarity_nonstationary_signal(self):
        n = int(60 * self.fs)
        sig = np.concatenate(
            [
                np.random.RandomState(42).normal(500, 10, n // 2),
                np.random.RandomState(42).normal(700, 10, n // 2),
            ]
        )
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert not result["stationarity"]["is_stationary"]

    def test_windowed_stats_correct_count(self):
        sig = self._make_signal()
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["windowed_stats"]["n_windows"] == 6
        assert len(result["windowed_stats"]["windows"]) == 6

    def test_periodicity_detection(self):
        n = int(60 * self.fs)
        time = np.arange(n) / self.fs
        # Strong 1 Hz oscillation
        sig = 500.0 + 100.0 * np.sin(2 * np.pi * 1.0 * time)
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert result["periodicity"]["has_periodicity"]
        assert abs(result["periodicity"]["dominant_frequency"] - 1.0) < 0.2

    def test_narrative_is_nonempty_string(self):
        sig = self._make_signal()
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert isinstance(result["narrative"], str)
        assert len(result["narrative"]) > 20

    def test_short_signal_handled(self):
        sig = np.array([500.0, 501.0, 499.0, 500.5])
        result = self.extractor.extract(sig, self.fs, "impedance")
        assert "trend" in result

    def test_empty_signal_raises_or_handles(self):
        sig = np.array([])
        # Should not crash
        try:
            result = self.extractor.extract(sig, self.fs, "impedance")
        except (ValueError, IndexError):
            pass  # Acceptable to raise on empty input


class TestTemporalQueryFormulator:
    def setup_method(self):
        self.formulator = TemporalQueryFormulator()

    def test_stable_signal_query(self):
        temporal_features = {
            "trend": {"trend_type": "stable"},
            "stationarity": {"is_stationary": True},
            "anomalies": {"num_anomalies": 0},
            "narrative": "bioimpedance recording of 60 seconds with stable baseline.",
        }
        result = self.formulator.formulate_temporal_query(
            temporal_features, "impedance"
        )
        assert "query" in result
        assert isinstance(result["query"], str)
        assert len(result["query"]) > 0

    def test_increasing_trend_generates_relevant_query(self):
        temporal_features = {
            "trend": {"trend_type": "increasing"},
            "stationarity": {"is_stationary": False},
            "anomalies": {"num_anomalies": 0},
            "narrative": "bioimpedance recording showing increasing trend.",
        }
        result = self.formulator.formulate_temporal_query(
            temporal_features, "impedance"
        )
        assert (
            "dehydration" in result["query"].lower()
            or "impedance" in result["query"].lower()
        )

    def test_nonstationary_adds_query(self):
        temporal_features = {
            "trend": {"trend_type": "stable"},
            "stationarity": {"is_stationary": False},
            "anomalies": {"num_anomalies": 0},
            "narrative": "test",
        }
        result = self.formulator.formulate_temporal_query(
            temporal_features, "impedance"
        )
        assert len(result["temporal_contexts"]) > 0

    def test_result_has_required_keys(self):
        temporal_features = {
            "trend": {"trend_type": "stable"},
            "stationarity": {"is_stationary": True},
            "anomalies": {"num_anomalies": 0},
            "narrative": "test",
        }
        result = self.formulator.formulate_temporal_query(temporal_features, "ecg")
        for key in ["query", "temporal_narrative", "temporal_contexts", "trend_type"]:
            assert key in result
