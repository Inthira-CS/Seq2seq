"""Data preprocessing and loading utilities"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader
from typing import Tuple, Dict

class TimeSeriesPreprocessor:
    """Preprocess and prepare time series data"""
    
    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.15):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.scaler = StandardScaler()
        
    def prepare_data(self, df: pd.DataFrame, sequence_length: int, 
                     forecast_horizon: int) -> Dict:
        """Prepare train/val/test splits with proper scaling"""
        
        # Remove timestamp column if exists
        if 'timestamp' in df.columns:
            df = df.drop('timestamp', axis=1)
        
        data = df.values
        
        # Split data
        train_size = int(len(data) * self.train_ratio)
        val_size = int(len(data) * self.val_ratio)
        
        train_data = data[:train_size]
        val_data = data[train_size:train_size + val_size]
        test_data = data[train_size + val_size:]
        
        # Fit scaler on training data only
        self.scaler.fit(train_data)
        
        # Transform all splits
        train_scaled = self.scaler.transform(train_data)
        val_scaled = self.scaler.transform(val_data)
        test_scaled = self.scaler.transform(test_data)
        
        return {
            'train': train_scaled,
            'val': val_scaled,
            'test': test_scaled,
            'scaler': self.scaler
        }
    
    def create_dataloaders(self, data_dict: Dict, seq_length: int, 
                          forecast_horizon: int, batch_size: int) -> Dict:
        """Create PyTorch DataLoaders"""
        from .dataset_generator import TimeSeriesDataset
        
        train_dataset = TimeSeriesDataset(data_dict['train'], seq_length, forecast_horizon)
        val_dataset = TimeSeriesDataset(data_dict['val'], seq_length, forecast_horizon)
        test_dataset = TimeSeriesDataset(data_dict['test'], seq_length, forecast_horizon)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }