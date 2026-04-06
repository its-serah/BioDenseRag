"""
Synthetic biomedical sensor data generators for controlled experiments
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class PhysiologicalState:
    """Represent a physiological state with associated parameters"""
    name: str
    impedance_mean: float
    impedance_std: float
    temperature_mean: float
    temperature_std: float
    description: str


class SyntheticImpedanceGenerator:
    """
    Generate synthetic bioelectrical impedance data
    Models different hydration and body composition states
    """
    
    PHYSIOLOGICAL_STATES = {
        'normal_hydration': PhysiologicalState(
            name='Normal Hydration',
            impedance_mean=500.0,  # Ohms
            impedance_std=50.0,
            temperature_mean=36.8,
            temperature_std=0.3,
            description='Well-hydrated, normal tissue conductivity'
        ),
        'dehydrated': PhysiologicalState(
            name='Dehydrated',
            impedance_mean=650.0,  # Higher impedance
            impedance_std=60.0,
            temperature_mean=37.2,
            temperature_std=0.4,
            description='Reduced tissue water content, increased impedance'
        ),
        'overhydrated': PhysiologicalState(
            name='Overhydrated',
            impedance_mean=380.0,  # Lower impedance
            impedance_std=40.0,
            temperature_mean=36.5,
            temperature_std=0.3,
            description='Excess fluid, decreased impedance'
        ),
        'high_fat': PhysiologicalState(
            name='High Body Fat',
            impedance_mean=580.0,
            impedance_std=55.0,
            temperature_mean=36.9,
            temperature_std=0.3,
            description='High adipose tissue, increased impedance'
        ),
        'athletic': PhysiologicalState(
            name='Athletic Build',
            impedance_mean=420.0,  # Lower impedance due to muscle
            impedance_std=45.0,
            temperature_mean=36.7,
            temperature_std=0.3,
            description='High muscle mass, lower impedance'
        ),
    }
    
    def __init__(self, fs: float = 100.0, seed: Optional[int] = None):
        """
        Args:
            fs: Sampling frequency (Hz)
            seed: Random seed for reproducibility
        """
        self.fs = fs
        self.rng = np.random.RandomState(seed)
    
    def generate(
        self,
        state: str,
        duration: float = 60.0,
        add_noise: bool = True,
        noise_level: float = 0.05
    ) -> Dict:
        """
        Generate impedance time series for a given physiological state
        
        Args:
            state: Physiological state key
            duration: Duration in seconds
            add_noise: Whether to add measurement noise
            noise_level: Relative noise level (fraction of signal)
        
        Returns:
            Dict with impedance signal and metadata
        """
        if state not in self.PHYSIOLOGICAL_STATES:
            raise ValueError(f"Unknown state: {state}. Choose from {list(self.PHYSIOLOGICAL_STATES.keys())}")
        
        phys_state = self.PHYSIOLOGICAL_STATES[state]
        n_samples = int(duration * self.fs)
        time = np.arange(n_samples) / self.fs
        
        # Base impedance with slow drift (breathing, movement artifacts)
        base_impedance = self.rng.normal(
            phys_state.impedance_mean,
            phys_state.impedance_std,
            n_samples
        )
        
        # Add physiological variations
        # Respiratory modulation (~0.25 Hz)
        resp_freq = 0.25
        resp_modulation = 10 * np.sin(2 * np.pi * resp_freq * time)
        
        # Cardiac modulation (~1 Hz, smaller amplitude)
        cardiac_freq = 1.0
        cardiac_modulation = 3 * np.sin(2 * np.pi * cardiac_freq * time)
        
        impedance = base_impedance + resp_modulation + cardiac_modulation
        
        # Add measurement noise
        if add_noise:
            noise = self.rng.normal(0, noise_level * phys_state.impedance_mean, n_samples)
            impedance += noise
        
        # Ensure non-negative
        impedance = np.maximum(impedance, 50.0)
        
        # Generate corresponding temperature
        temperature = self.rng.normal(
            phys_state.temperature_mean,
            phys_state.temperature_std,
            n_samples
        )
        
        return {
            'impedance': impedance,
            'temperature': temperature,
            'time': time,
            'fs': self.fs,
            'state': state,
            'state_description': phys_state.description,
            'units': {'impedance': 'Ohms', 'temperature': 'Celsius'},
            'ground_truth': {
                'mean_impedance': phys_state.impedance_mean,
                'mean_temperature': phys_state.temperature_mean,
            }
        }
    
    def generate_batch(
        self,
        states: List[str],
        n_samples_per_state: int = 10,
        duration: float = 60.0
    ) -> List[Dict]:
        """Generate multiple samples across different states"""
        batch = []
        for state in states:
            for _ in range(n_samples_per_state):
                data = self.generate(state, duration=duration)
                batch.append(data)
        return batch


class SyntheticTemperatureGenerator:
    """
    Generate synthetic body temperature variations
    Models different stress, fatigue, and health states
    """
    
    TEMPERATURE_STATES = {
        'normal': (36.5, 37.2, 'Normal body temperature'),
        'mild_fever': (37.5, 38.0, 'Mild fever state'),
        'fever': (38.1, 39.0, 'Fever (infection/inflammation)'),
        'hypothermia_mild': (35.0, 36.0, 'Mild hypothermia'),
        'stress': (37.0, 37.5, 'Elevated due to stress response'),
        'post_exercise': (37.5, 38.2, 'Post-exercise elevation'),
    }
    
    def __init__(self, fs: float = 1.0, seed: Optional[int] = None):
        """
        Args:
            fs: Sampling frequency (Hz) - typically low for temperature
            seed: Random seed
        """
        self.fs = fs
        self.rng = np.random.RandomState(seed)
    
    def generate(
        self,
        state: str,
        duration: float = 3600.0,  # 1 hour default
        circadian_variation: bool = True
    ) -> Dict:
        """
        Generate temperature time series
        
        Args:
            state: Temperature state key
            duration: Duration in seconds
            circadian_variation: Add daily rhythm variation
        
        Returns:
            Dict with temperature signal and metadata
        """
        if state not in self.TEMPERATURE_STATES:
            raise ValueError(f"Unknown state: {state}. Choose from {list(self.TEMPERATURE_STATES.keys())}")
        
        temp_min, temp_max, description = self.TEMPERATURE_STATES[state]
        n_samples = int(duration * self.fs)
        time = np.arange(n_samples) / self.fs
        
        # Base temperature
        temp_mean = (temp_min + temp_max) / 2
        temp_std = (temp_max - temp_min) / 6  # 3-sigma range
        temperature = self.rng.normal(temp_mean, temp_std, n_samples)
        
        # Add circadian rhythm (if duration is long enough)
        if circadian_variation and duration > 7200:  # > 2 hours
            circadian_period = 86400  # 24 hours in seconds
            circadian_amplitude = 0.5  # ±0.5°C daily variation
            circadian = circadian_amplitude * np.sin(
                2 * np.pi * time / circadian_period - np.pi / 2
            )
            temperature += circadian
        
        # Add measurement noise
        noise = self.rng.normal(0, 0.05, n_samples)
        temperature += noise
        
        return {
            'temperature': temperature,
            'time': time,
            'fs': self.fs,
            'state': state,
            'state_description': description,
            'units': 'Celsius',
            'ground_truth': {
                'mean_temperature': temp_mean,
                'temp_range': (temp_min, temp_max),
            }
        }
