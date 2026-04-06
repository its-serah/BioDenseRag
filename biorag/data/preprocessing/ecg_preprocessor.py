"""
ECG signal preprocessing and quality assessment
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple, Optional


class ECGPreprocessor:
    """Preprocess ECG signals for analysis"""
    
    def __init__(self, fs: float = 360.0):
        """
        Args:
            fs: Sampling frequency in Hz
        """
        self.fs = fs
    
    def bandpass_filter(
        self,
        ecg: np.ndarray,
        lowcut: float = 0.5,
        highcut: float = 40.0,
        order: int = 4
    ) -> np.ndarray:
        """
        Apply bandpass Butterworth filter
        
        Args:
            ecg: ECG signal
            lowcut: Low cutoff frequency (Hz)
            highcut: High cutoff frequency (Hz)
            order: Filter order
        
        Returns:
            Filtered ECG signal
        """
        nyq = 0.5 * self.fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(order, [low, high], btype='band')
        return signal.filtfilt(b, a, ecg)
    
    def remove_baseline_wander(
        self,
        ecg: np.ndarray,
        cutoff: float = 0.5
    ) -> np.ndarray:
        """
        Remove baseline wander using highpass filter
        
        Args:
            ecg: ECG signal
            cutoff: Cutoff frequency (Hz)
        
        Returns:
            Corrected ECG signal
        """
        nyq = 0.5 * self.fs
        normal_cutoff = cutoff / nyq
        b, a = signal.butter(1, normal_cutoff, btype='high')
        return signal.filtfilt(b, a, ecg)
    
    def normalize(
        self,
        ecg: np.ndarray,
        method: str = 'zscore'
    ) -> Tuple[np.ndarray, Dict]:
        """
        Normalize ECG signal
        
        Args:
            ecg: ECG signal
            method: Normalization method ('zscore', 'minmax', 'robust')
        
        Returns:
            Normalized signal and normalization parameters
        """
        if method == 'zscore':
            mean = np.mean(ecg)
            std = np.std(ecg)
            normalized = (ecg - mean) / (std + 1e-8)
            params = {'mean': mean, 'std': std}
        
        elif method == 'minmax':
            min_val = np.min(ecg)
            max_val = np.max(ecg)
            normalized = (ecg - min_val) / (max_val - min_val + 1e-8)
            params = {'min': min_val, 'max': max_val}
        
        elif method == 'robust':
            median = np.median(ecg)
            iqr = np.percentile(ecg, 75) - np.percentile(ecg, 25)
            normalized = (ecg - median) / (iqr + 1e-8)
            params = {'median': median, 'iqr': iqr}
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return normalized, params
    
    def detect_r_peaks(
        self,
        ecg: np.ndarray,
        distance: Optional[int] = None
    ) -> np.ndarray:
        """
        Simple R-peak detection using scipy.signal.find_peaks
        
        Args:
            ecg: ECG signal (should be preprocessed)
            distance: Minimum distance between peaks (samples)
        
        Returns:
            Array of R-peak indices
        """
        if distance is None:
            # Default: minimum 0.4s between peaks (max HR ~150 bpm)
            distance = int(0.4 * self.fs)
        
        # Find peaks with minimum distance and height
        peaks, _ = signal.find_peaks(
            ecg,
            distance=distance,
            height=np.mean(ecg) + 0.5 * np.std(ecg)
        )
        return peaks
    
    def preprocess(
        self,
        ecg: np.ndarray,
        apply_bandpass: bool = True,
        remove_baseline: bool = True,
        normalize: bool = True
    ) -> Dict:
        """
        Full preprocessing pipeline
        
        Args:
            ecg: Raw ECG signal
            apply_bandpass: Apply bandpass filter
            remove_baseline: Remove baseline wander
            normalize: Normalize signal
        
        Returns:
            Dict with processed signal and parameters
        """
        processed = ecg.copy()
        steps = []
        
        if remove_baseline:
            processed = self.remove_baseline_wander(processed)
            steps.append('baseline_removal')
        
        if apply_bandpass:
            processed = self.bandpass_filter(processed)
            steps.append('bandpass_filter')
        
        norm_params = None
        if normalize:
            processed, norm_params = self.normalize(processed, method='zscore')
            steps.append('normalization')
        
        return {
            'signal': processed,
            'fs': self.fs,
            'preprocessing_steps': steps,
            'normalization_params': norm_params
        }
