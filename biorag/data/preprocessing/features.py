"""
Feature extraction from biomedical sensor signals
"""

import numpy as np
from typing import Dict, List
from scipy import signal


def extract_ecg_features(
    ecg: np.ndarray,
    fs: float,
    r_peaks: np.ndarray
) -> Dict:
    """
    Extract clinical features from ECG signal
    
    Args:
        ecg: ECG signal
        fs: Sampling frequency
        r_peaks: R-peak indices
    
    Returns:
        Dictionary of ECG features
    """
    features = {}
    
    # Heart rate features
    if len(r_peaks) > 1:
        rr_intervals = np.diff(r_peaks) / fs  # RR intervals in seconds
        heart_rates = 60.0 / rr_intervals  # Convert to BPM
        
        features['mean_hr'] = float(np.mean(heart_rates))
        features['std_hr'] = float(np.std(heart_rates))
        features['min_hr'] = float(np.min(heart_rates))
        features['max_hr'] = float(np.max(heart_rates))
        
        # HRV features
        features['rmssd'] = float(np.sqrt(np.mean(np.diff(rr_intervals) ** 2)))  # RMSSD
        features['sdnn'] = float(np.std(rr_intervals))  # SDNN
        features['mean_rr'] = float(np.mean(rr_intervals))
        features['std_rr'] = float(np.std(rr_intervals))
        
        # NN50: number of successive RR intervals that differ by > 50ms
        nn50 = np.sum(np.abs(np.diff(rr_intervals)) > 0.05)
        features['nn50'] = int(nn50)
        features['pnn50'] = float(nn50 / len(rr_intervals) * 100)
    else:
        # Not enough peaks
        for key in ['mean_hr', 'std_hr', 'min_hr', 'max_hr', 'rmssd', 'sdnn', 
                    'mean_rr', 'std_rr', 'nn50', 'pnn50']:
            features[key] = None
    
    # Signal quality features
    features['signal_mean'] = float(np.mean(ecg))
    features['signal_std'] = float(np.std(ecg))
    features['signal_range'] = float(np.ptp(ecg))
    features['n_peaks'] = int(len(r_peaks))
    
    # Frequency domain features (simplified)
    if len(ecg) > 256:
        freqs, psd = signal.welch(ecg, fs=fs, nperseg=min(256, len(ecg)))
        features['dominant_freq'] = float(freqs[np.argmax(psd)])
        features['total_power'] = float(np.sum(psd))
    else:
        features['dominant_freq'] = None
        features['total_power'] = None
    
    return features


def extract_ppg_features(
    ppg: np.ndarray,
    fs: float
) -> Dict:
    """
    Extract features from PPG signal
    
    Args:
        ppg: PPG signal
        fs: Sampling frequency
    
    Returns:
        Dictionary of PPG features
    """
    features = {}
    
    # Detect peaks (systolic peaks)
    min_distance = int(0.5 * fs)  # Minimum 0.5s between peaks
    peaks, peak_properties = signal.find_peaks(
        ppg,
        distance=min_distance,
        prominence=0.3 * np.std(ppg)
    )
    
    if len(peaks) > 1:
        # Pulse rate
        pulse_intervals = np.diff(peaks) / fs
        pulse_rates = 60.0 / pulse_intervals
        
        features['mean_pulse_rate'] = float(np.mean(pulse_rates))
        features['std_pulse_rate'] = float(np.std(pulse_rates))
        features['min_pulse_rate'] = float(np.min(pulse_rates))
        features['max_pulse_rate'] = float(np.max(pulse_rates))
        
        # Pulse rate variability
        features['pulse_sdnn'] = float(np.std(pulse_intervals))
        features['pulse_rmssd'] = float(np.sqrt(np.mean(np.diff(pulse_intervals) ** 2)))
    else:
        for key in ['mean_pulse_rate', 'std_pulse_rate', 'min_pulse_rate', 
                    'max_pulse_rate', 'pulse_sdnn', 'pulse_rmssd']:
            features[key] = None
    
    # Amplitude features
    features['mean_amplitude'] = float(np.mean(ppg))
    features['std_amplitude'] = float(np.std(ppg))
    features['amplitude_range'] = float(np.ptp(ppg))
    features['n_pulses'] = int(len(peaks))
    
    return features


def extract_impedance_features(
    impedance: np.ndarray,
    temperature: np.ndarray,
    fs: float
) -> Dict:
    """
    Extract features from impedance and temperature signals
    
    Args:
        impedance: Impedance signal (Ohms)
        temperature: Temperature signal (Celsius)
        fs: Sampling frequency
    
    Returns:
        Dictionary of features
    """
    features = {}
    
    # Impedance statistics
    features['mean_impedance'] = float(np.mean(impedance))
    features['std_impedance'] = float(np.std(impedance))
    features['min_impedance'] = float(np.min(impedance))
    features['max_impedance'] = float(np.max(impedance))
    features['median_impedance'] = float(np.median(impedance))
    
    # Temperature statistics
    features['mean_temperature'] = float(np.mean(temperature))
    features['std_temperature'] = float(np.std(temperature))
    features['min_temperature'] = float(np.min(temperature))
    features['max_temperature'] = float(np.max(temperature))
    features['median_temperature'] = float(np.median(temperature))
    
    # Trend features (linear regression slope)
    time = np.arange(len(impedance)) / fs
    impedance_slope = np.polyfit(time, impedance, 1)[0]
    temperature_slope = np.polyfit(time, temperature, 1)[0]
    
    features['impedance_trend'] = float(impedance_slope)
    features['temperature_trend'] = float(temperature_slope)
    
    # Variability (coefficient of variation)
    features['impedance_cv'] = float(np.std(impedance) / (np.mean(impedance) + 1e-8))
    features['temperature_cv'] = float(np.std(temperature) / (np.mean(temperature) + 1e-8))
    
    return features


def create_text_summary(features: Dict, sensor_type: str) -> str:
    """
    Create human-readable text summary of sensor features
    
    Args:
        features: Dictionary of extracted features
        sensor_type: Type of sensor ('ecg', 'ppg', 'impedance')
    
    Returns:
        Text summary string
    """
    if sensor_type == 'ecg':
        if features.get('mean_hr') is not None:
            summary = (
                f"ECG Analysis: Mean heart rate {features['mean_hr']:.1f} BPM "
                f"(range {features['min_hr']:.1f}-{features['max_hr']:.1f} BPM). "
                f"Heart rate variability SDNN={features['sdnn']:.3f}s, "
                f"RMSSD={features['rmssd']:.3f}s. "
                f"Detected {features['n_peaks']} R-peaks."
            )
        else:
            summary = "ECG Analysis: Insufficient data for heart rate calculation."
    
    elif sensor_type == 'ppg':
        if features.get('mean_pulse_rate') is not None:
            summary = (
                f"PPG Analysis: Mean pulse rate {features['mean_pulse_rate']:.1f} BPM "
                f"(range {features['min_pulse_rate']:.1f}-{features['max_pulse_rate']:.1f} BPM). "
                f"Pulse rate variability SDNN={features['pulse_sdnn']:.3f}s. "
                f"Detected {features['n_pulses']} pulses."
            )
        else:
            summary = "PPG Analysis: Insufficient data for pulse rate calculation."
    
    elif sensor_type == 'impedance':
        summary = (
            f"Bioimpedance Analysis: Mean impedance {features['mean_impedance']:.1f} Ω "
            f"(±{features['std_impedance']:.1f} Ω). "
            f"Mean temperature {features['mean_temperature']:.2f}°C "
            f"(±{features['std_temperature']:.2f}°C). "
            f"Impedance trend: {features['impedance_trend']:.2f} Ω/s, "
            f"Temperature trend: {features['temperature_trend']:.4f}°C/s."
        )
    
    else:
        summary = f"Unknown sensor type: {sensor_type}"
    
    return summary
