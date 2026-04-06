"""
Temporal Reasoning Module for Sensor Signal Dynamics

Novel contribution: Standard RAG approaches flatten time-series sensor data
into static statistics (mean, std, etc.), losing temporal dynamics. This module
extracts temporal patterns — trends, transitions, periodicity changes, and
anomalous segments — and translates them into temporally-aware retrieval queries.

Example: Instead of "impedance 650 Ohms" (static), this produces
"impedance rising from 500 to 700 Ohms over 30 minutes, suggesting progressive
dehydration" (temporal), leading to more relevant literature retrieval.
"""

import numpy as np
from scipy import signal, stats
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalFeatureExtractor:
    """
    Extracts temporal dynamics from sensor signals beyond simple statistics.
    """

    def __init__(self, min_segment_seconds: float = 10.0):
        """
        Args:
            min_segment_seconds: Minimum segment duration for change detection
        """
        self.min_segment_seconds = min_segment_seconds

    def extract(self, signal_data: np.ndarray, fs: float, sensor_type: str) -> Dict:
        """
        Extract temporal features from a sensor signal.

        Args:
            signal_data: 1D signal array
            fs: Sampling frequency
            sensor_type: Type of sensor

        Returns:
            Dict with temporal features
        """
        features = {}

        # Trend analysis
        features["trend"] = self._analyze_trend(signal_data, fs)

        # Change point detection
        features["change_points"] = self._detect_change_points(signal_data, fs)

        # Stationarity test
        features["stationarity"] = self._test_stationarity(signal_data, fs)

        # Windowed statistics (temporal evolution)
        features["windowed_stats"] = self._compute_windowed_stats(signal_data, fs)

        # Periodicity analysis
        features["periodicity"] = self._analyze_periodicity(signal_data, fs)

        # Anomalous segments
        features["anomalies"] = self._detect_anomalous_segments(signal_data, fs)

        # Generate temporal narrative
        features["narrative"] = self._generate_temporal_narrative(
            features, sensor_type, fs, len(signal_data)
        )

        return features

    def _analyze_trend(self, sig: np.ndarray, fs: float) -> Dict:
        """Analyze overall trend using linear regression and segmented regression."""
        time = np.arange(len(sig)) / fs

        # Overall linear trend
        slope, intercept, r_value, p_value, std_err = stats.linregress(time, sig)

        # Classify trend
        duration = len(sig) / fs
        total_change = slope * duration
        mean_val = np.mean(sig)
        relative_change = abs(total_change) / (abs(mean_val) + 1e-8)

        if relative_change < 0.02:
            trend_type = "stable"
        elif slope > 0:
            trend_type = "increasing"
        else:
            trend_type = "decreasing"

        # Segmented trend (split into halves)
        mid = len(sig) // 2
        first_half_mean = np.mean(sig[:mid])
        second_half_mean = np.mean(sig[mid:])
        half_change = (second_half_mean - first_half_mean) / (
            abs(first_half_mean) + 1e-8
        )

        return {
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_value**2),
            "p_value": float(p_value),
            "trend_type": trend_type,
            "total_change": float(total_change),
            "relative_change": float(relative_change),
            "first_half_mean": float(first_half_mean),
            "second_half_mean": float(second_half_mean),
            "half_change_ratio": float(half_change),
        }

    def _detect_change_points(self, sig: np.ndarray, fs: float) -> Dict:
        """
        Detect change points using CUSUM-like algorithm.
        Identifies moments where the signal statistics shift significantly.
        """
        min_samples = int(self.min_segment_seconds * fs)
        if len(sig) < min_samples * 2:
            return {"num_changes": 0, "change_times": [], "segments": []}

        # Sliding window mean difference
        window_size = min_samples
        n_windows = len(sig) // window_size

        if n_windows < 2:
            return {"num_changes": 0, "change_times": [], "segments": []}

        window_means = []
        window_stds = []
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window_means.append(np.mean(sig[start:end]))
            window_stds.append(np.std(sig[start:end]))

        window_means = np.array(window_means)

        # Detect significant changes between consecutive windows
        change_points = []
        overall_std = np.std(sig)

        for i in range(1, len(window_means)):
            diff = abs(window_means[i] - window_means[i - 1])
            if diff > 2 * overall_std:  # 2-sigma threshold
                change_time = i * window_size / fs
                change_points.append(
                    {
                        "time_seconds": float(change_time),
                        "sample_index": i * window_size,
                        "magnitude": float(diff),
                        "direction": (
                            "increase"
                            if window_means[i] > window_means[i - 1]
                            else "decrease"
                        ),
                    }
                )

        # Build segments
        segments = []
        seg_starts = [0] + [cp["sample_index"] for cp in change_points]
        seg_ends = [cp["sample_index"] for cp in change_points] + [len(sig)]

        for start, end in zip(seg_starts, seg_ends):
            segment = sig[start:end]
            segments.append(
                {
                    "start_time": float(start / fs),
                    "end_time": float(end / fs),
                    "duration": float((end - start) / fs),
                    "mean": float(np.mean(segment)),
                    "std": float(np.std(segment)),
                }
            )

        return {
            "num_changes": len(change_points),
            "change_times": change_points,
            "segments": segments,
        }

    def _test_stationarity(self, sig: np.ndarray, fs: float) -> Dict:
        """
        Test signal stationarity using Augmented Dickey-Fuller-like approach.
        Non-stationary signals suggest changing physiological state.
        """
        # Simple stationarity check: compare first/last quarter statistics
        quarter = len(sig) // 4
        if quarter < 10:
            return {"is_stationary": True, "confidence": 0.0}

        first_q = sig[:quarter]
        last_q = sig[-quarter:]

        # Two-sample t-test
        t_stat, p_value = stats.ttest_ind(first_q, last_q)

        # Levene's test for equal variances
        lev_stat, lev_p = stats.levene(first_q, last_q)

        is_stationary = p_value > 0.05 and lev_p > 0.05

        return {
            "is_stationary": bool(is_stationary),
            "mean_test_p": float(p_value),
            "variance_test_p": float(lev_p),
            "first_quarter_mean": float(np.mean(first_q)),
            "last_quarter_mean": float(np.mean(last_q)),
            "first_quarter_std": float(np.std(first_q)),
            "last_quarter_std": float(np.std(last_q)),
        }

    def _compute_windowed_stats(
        self, sig: np.ndarray, fs: float, n_windows: int = 6
    ) -> Dict:
        """Compute statistics in temporal windows to track evolution."""
        window_size = len(sig) // n_windows
        if window_size < 10:
            return {"windows": []}

        windows = []
        for i in range(n_windows):
            start = i * window_size
            end = min(start + window_size, len(sig))
            segment = sig[start:end]

            windows.append(
                {
                    "window_index": i,
                    "start_time": float(start / fs),
                    "end_time": float(end / fs),
                    "mean": float(np.mean(segment)),
                    "std": float(np.std(segment)),
                    "min": float(np.min(segment)),
                    "max": float(np.max(segment)),
                    "median": float(np.median(segment)),
                }
            )

        # Compute trajectory of means
        means = [w["mean"] for w in windows]
        mean_trajectory_slope = (
            np.polyfit(range(len(means)), means, 1)[0] if len(means) > 1 else 0.0
        )

        return {
            "windows": windows,
            "n_windows": n_windows,
            "mean_trajectory_slope": float(mean_trajectory_slope),
        }

    def _analyze_periodicity(self, sig: np.ndarray, fs: float) -> Dict:
        """Analyze periodic components of the signal."""
        if len(sig) < 256:
            return {"dominant_frequency": None, "has_periodicity": False}

        # Compute power spectral density
        nperseg = min(256, len(sig))
        freqs, psd = signal.welch(sig, fs=fs, nperseg=nperseg)

        # Find dominant frequency (excluding DC)
        valid_mask = freqs > 0.01  # Exclude very low frequencies
        if not np.any(valid_mask):
            return {"dominant_frequency": None, "has_periodicity": False}

        valid_freqs = freqs[valid_mask]
        valid_psd = psd[valid_mask]

        dominant_idx = np.argmax(valid_psd)
        dominant_freq = valid_freqs[dominant_idx]
        dominant_power = valid_psd[dominant_idx]
        total_power = np.sum(valid_psd)

        # Check if dominant frequency is significant
        power_ratio = dominant_power / (total_power + 1e-8)
        has_periodicity = power_ratio > 0.15  # >15% of power in one freq

        # Categorize frequency bands
        bands = {}
        freq_bands = {
            "very_low": (0.003, 0.04),
            "low": (0.04, 0.15),
            "high": (0.15, 0.4),
            "very_high": (0.4, fs / 2),
        }

        for band_name, (f_low, f_high) in freq_bands.items():
            band_mask = (valid_freqs >= f_low) & (valid_freqs < f_high)
            band_power = np.sum(valid_psd[band_mask]) if np.any(band_mask) else 0.0
            bands[band_name] = float(band_power / (total_power + 1e-8))

        return {
            "dominant_frequency": float(dominant_freq),
            "dominant_power_ratio": float(power_ratio),
            "has_periodicity": bool(has_periodicity),
            "total_power": float(total_power),
            "frequency_bands": bands,
        }

    def _detect_anomalous_segments(self, sig: np.ndarray, fs: float) -> Dict:
        """Detect segments that deviate significantly from the overall signal."""
        window_size = int(self.min_segment_seconds * fs)
        if len(sig) < window_size * 2:
            return {"num_anomalies": 0, "anomalous_segments": []}

        overall_mean = np.mean(sig)
        overall_std = np.std(sig)
        threshold = 3.0  # 3-sigma

        anomalies = []
        step = window_size // 2  # 50% overlap

        for start in range(0, len(sig) - window_size, step):
            end = start + window_size
            segment_mean = np.mean(sig[start:end])

            z_score = abs(segment_mean - overall_mean) / (overall_std + 1e-8)

            if z_score > threshold:
                anomalies.append(
                    {
                        "start_time": float(start / fs),
                        "end_time": float(end / fs),
                        "duration": float(window_size / fs),
                        "segment_mean": float(segment_mean),
                        "z_score": float(z_score),
                        "direction": "high" if segment_mean > overall_mean else "low",
                    }
                )

        return {
            "num_anomalies": len(anomalies),
            "anomalous_segments": anomalies,
            "detection_threshold": threshold,
        }

    def _generate_temporal_narrative(
        self, features: Dict, sensor_type: str, fs: float, signal_length: int
    ) -> str:
        """
        Generate a human-readable temporal narrative from extracted features.
        This narrative is used as the retrieval query instead of static statistics.
        """
        duration = signal_length / fs
        parts = []

        # Signal type and duration
        type_names = {"ecg": "ECG", "ppg": "PPG", "impedance": "bioimpedance"}
        type_name = type_names.get(sensor_type, sensor_type)
        parts.append(f"{type_name} recording of {duration:.0f} seconds")

        # Trend
        trend = features.get("trend", {})
        trend_type = trend.get("trend_type", "stable")
        if trend_type != "stable":
            change = trend.get("total_change", 0)
            parts.append(
                f"showing {trend_type} trend with total change of {abs(change):.1f}"
            )
        else:
            parts.append("with stable baseline")

        # Change points
        cp = features.get("change_points", {})
        n_changes = cp.get("num_changes", 0)
        if n_changes > 0:
            change_times = [c["time_seconds"] for c in cp.get("change_times", [])]
            parts.append(
                f"with {n_changes} significant state change(s) at "
                f"{', '.join(f'{t:.0f}s' for t in change_times[:3])}"
            )

        # Stationarity
        stat = features.get("stationarity", {})
        if not stat.get("is_stationary", True):
            first_mean = stat.get("first_quarter_mean", 0)
            last_mean = stat.get("last_quarter_mean", 0)
            parts.append(
                f"non-stationary signal (mean shifted from {first_mean:.1f} to {last_mean:.1f})"
            )

        # Anomalies
        anom = features.get("anomalies", {})
        n_anom = anom.get("num_anomalies", 0)
        if n_anom > 0:
            parts.append(f"{n_anom} anomalous segment(s) detected")

        # Periodicity
        period = features.get("periodicity", {})
        if period.get("has_periodicity", False):
            freq = period.get("dominant_frequency", 0)
            parts.append(f"dominant oscillation at {freq:.3f} Hz")

        return ". ".join(parts) + "."


class TemporalQueryFormulator:
    """
    Formulates retrieval queries that incorporate temporal dynamics.
    Produces more clinically relevant queries than static feature summaries.
    """

    # Temporal patterns mapped to clinical queries
    TEMPORAL_CLINICAL_MAPPING = {
        "impedance": {
            "increasing": {
                "query": "progressive dehydration impedance increase fluid loss monitoring",
                "context": "Rising impedance over time suggests progressive fluid loss",
            },
            "decreasing": {
                "query": "fluid retention overhydration impedance decrease edema",
                "context": "Falling impedance may indicate fluid accumulation",
            },
            "non_stationary": {
                "query": "dynamic hydration state change impedance variability clinical significance",
                "context": "Non-stationary impedance suggests active physiological changes",
            },
            "anomalous": {
                "query": "impedance anomaly artifact motion sensor reliability",
                "context": "Anomalous segments may indicate artifacts or acute events",
            },
        },
        "ecg": {
            "increasing": {
                "query": "progressive heart rate increase tachycardia onset",
                "context": "Gradually increasing heart rate",
            },
            "decreasing": {
                "query": "heart rate decrease bradycardia deceleration",
                "context": "Gradually decreasing heart rate",
            },
            "non_stationary": {
                "query": "heart rate variability change autonomic nervous system dynamics",
                "context": "Non-stationary cardiac rhythm",
            },
            "anomalous": {
                "query": "cardiac arrhythmia ECG anomaly abnormal rhythm detection",
                "context": "Anomalous ECG segments detected",
            },
        },
        "ppg": {
            "increasing": {
                "query": "pulse rate increase cardiovascular response peripheral perfusion",
                "context": "Increasing pulse rate",
            },
            "decreasing": {
                "query": "pulse rate decrease peripheral vasoconstriction perfusion",
                "context": "Decreasing pulse rate",
            },
            "non_stationary": {
                "query": "PPG signal variability vascular dynamics autonomic response",
                "context": "Non-stationary PPG signal",
            },
            "anomalous": {
                "query": "PPG artifact motion perfusion anomaly signal quality",
                "context": "Anomalous PPG segments",
            },
        },
    }

    def formulate_temporal_query(
        self,
        temporal_features: Dict,
        sensor_type: str,
        static_features: Optional[Dict] = None,
    ) -> Dict:
        """
        Build a temporally-aware retrieval query.

        Args:
            temporal_features: Output from TemporalFeatureExtractor
            sensor_type: Sensor type
            static_features: Optional static features for context

        Returns:
            Dict with query string and temporal context
        """
        queries = []
        contexts = []

        mapping = self.TEMPORAL_CLINICAL_MAPPING.get(sensor_type, {})

        # Add trend-based query
        trend = temporal_features.get("trend", {})
        trend_type = trend.get("trend_type", "stable")
        if trend_type in mapping:
            queries.append(mapping[trend_type]["query"])
            contexts.append(mapping[trend_type]["context"])

        # Add non-stationarity query
        stat = temporal_features.get("stationarity", {})
        if not stat.get("is_stationary", True) and "non_stationary" in mapping:
            queries.append(mapping["non_stationary"]["query"])
            contexts.append(mapping["non_stationary"]["context"])

        # Add anomaly query
        anom = temporal_features.get("anomalies", {})
        if anom.get("num_anomalies", 0) > 0 and "anomalous" in mapping:
            queries.append(mapping["anomalous"]["query"])
            contexts.append(mapping["anomalous"]["context"])

        # Include the temporal narrative
        narrative = temporal_features.get("narrative", "")

        # Combine into final query
        combined_query = " ".join(queries) if queries else narrative

        return {
            "query": combined_query,
            "temporal_narrative": narrative,
            "temporal_contexts": contexts,
            "trend_type": trend_type,
            "is_stationary": stat.get("is_stationary", True),
            "num_anomalies": anom.get("num_anomalies", 0),
        }
