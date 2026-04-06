"""
PhysioNet data loaders for real-world biomedical sensor data
"""

import wfdb
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PhysioNetECGLoader:
    """
    Load ECG data from PhysioNet databases (MIT-BIH, MIMIC-III, etc.)
    """
    
    SUPPORTED_DATABASES = {
        'mitdb': 'mit-bih-arrhythmia-database-1.0.0',
        'afdb': 'mit-bih-atrial-fibrillation-database-1.0.0',
        'svdb': 'mit-bih-supraventricular-arrhythmia-database-1.0.0',
    }
    
    def __init__(self, dataset: str = 'mitdb', data_dir: Optional[str] = None):
        """
        Args:
            dataset: Database name (mitdb, afdb, svdb)
            data_dir: Local directory for cached data
        """
        if dataset not in self.SUPPORTED_DATABASES:
            raise ValueError(f"Dataset {dataset} not supported. Choose from {list(self.SUPPORTED_DATABASES.keys())}")
        
        self.dataset = dataset
        self.database_name = self.SUPPORTED_DATABASES[dataset]
        self.data_dir = Path(data_dir) if data_dir else None
        
    def load(
        self, 
        record: str, 
        duration: Optional[float] = None,
        start: float = 0,
        channels: Optional[List[int]] = None
    ) -> Dict:
        """
        Load ECG record from PhysioNet
        
        Args:
            record: Record name (e.g., '100' for MIT-BIH)
            duration: Duration in seconds (None = entire record)
            start: Start time in seconds
            channels: Channel indices to load (None = all)
        
        Returns:
            Dict with keys: signal, fs, units, labels, annotations
        """
        try:
            # Download or read cached record
            if self.data_dir:
                record_path = self.data_dir / self.database_name / record
                if not record_path.exists():
                    logger.info(f"Downloading {record} from PhysioNet...")
                    wfdb.dl_database(self.database_name, str(self.data_dir / self.database_name))
                sig_data = wfdb.rdrecord(str(record_path), channels=channels)
            else:
                logger.info(f"Streaming {record} from PhysioNet...")
                sig_data = wfdb.rdrecord(
                    record, 
                    pn_dir=self.database_name,
                    channels=channels
                )
            
            # Extract time window
            fs = sig_data.fs
            start_sample = int(start * fs)
            if duration:
                end_sample = start_sample + int(duration * fs)
                signal = sig_data.p_signal[start_sample:end_sample]
            else:
                signal = sig_data.p_signal[start_sample:]
            
            # Load annotations if available
            try:
                if self.data_dir:
                    ann_path = self.data_dir / self.database_name / record
                    ann = wfdb.rdann(str(ann_path), 'atr')
                else:
                    ann = wfdb.rdann(record, 'atr', pn_dir=self.database_name)
                annotations = {
                    'sample': ann.sample,
                    'symbol': ann.symbol,
                    'aux_note': ann.aux_note
                }
            except FileNotFoundError:
                annotations = None
            
            return {
                'signal': signal,
                'fs': fs,
                'units': sig_data.units,
                'sig_name': sig_data.sig_name,
                'annotations': annotations,
                'record': record,
                'dataset': self.dataset
            }
            
        except Exception as e:
            logger.error(f"Error loading record {record}: {e}")
            raise
    
    def list_records(self) -> List[str]:
        """List available records in the database"""
        try:
            records = wfdb.get_record_list(self.database_name)
            return records
        except Exception as e:
            logger.error(f"Error listing records: {e}")
            return []


class PhysioNetPPGLoader:
    """
    Load PPG (Photoplethysmography) data from PhysioNet
    """
    
    SUPPORTED_DATABASES = {
        'mimic3wdb': 'mimic3wdb-matched/1.0',
        'bidmc': 'bidmc-ppg-and-respiration-database-1.0.0',
    }
    
    def __init__(self, dataset: str = 'bidmc', data_dir: Optional[str] = None):
        """
        Args:
            dataset: Database name (mimic3wdb, bidmc)
            data_dir: Local directory for cached data
        """
        if dataset not in self.SUPPORTED_DATABASES:
            raise ValueError(f"Dataset {dataset} not supported. Choose from {list(self.SUPPORTED_DATABASES.keys())}")
        
        self.dataset = dataset
        self.database_name = self.SUPPORTED_DATABASES[dataset]
        self.data_dir = Path(data_dir) if data_dir else None
    
    def load(
        self,
        record: str,
        duration: Optional[float] = None,
        start: float = 0
    ) -> Dict:
        """
        Load PPG record
        
        Args:
            record: Record name
            duration: Duration in seconds
            start: Start time in seconds
        
        Returns:
            Dict with PPG signal data
        """
        try:
            if self.data_dir:
                record_path = self.data_dir / self.database_name / record
                if not record_path.exists():
                    logger.info(f"Downloading {record} from PhysioNet...")
                    wfdb.dl_database(self.database_name, str(self.data_dir / self.database_name))
                sig_data = wfdb.rdrecord(str(record_path))
            else:
                logger.info(f"Streaming {record} from PhysioNet...")
                sig_data = wfdb.rdrecord(record, pn_dir=self.database_name)
            
            fs = sig_data.fs
            start_sample = int(start * fs)
            if duration:
                end_sample = start_sample + int(duration * fs)
                signal = sig_data.p_signal[start_sample:end_sample]
            else:
                signal = sig_data.p_signal[start_sample:]
            
            return {
                'signal': signal,
                'fs': fs,
                'units': sig_data.units,
                'sig_name': sig_data.sig_name,
                'record': record,
                'dataset': self.dataset
            }
            
        except Exception as e:
            logger.error(f"Error loading PPG record {record}: {e}")
            raise
