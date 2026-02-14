"""Time series dataset generation and PyTorch Dataset class"""
import numpy as np
import pandas as pd
from typing import Tuple
import torch

class TimeSeriesGenerator:
    """Generate complex multivariate time series with seasonality and trends"""
    
    def __init__(self, num_samples: int = 10000, num_features: int = 5, seed: int = 42):
        self.num_samples = num_samples
        self.num_features = num_features
        np.random.seed(seed)
        
    def generate_synthetic_data(self) -> pd.DataFrame:
        """Generate synthetic multivariate time series with complex patterns"""
        time = np.arange(self.num_samples)
        data = {}
        
        for i in range(self.num_features):
            # Trend component
            trend = 0.05 * time + 10
            
            # Multiple seasonal components
            seasonal_yearly = 5 * np.sin(2 * np.pi * time / 365)
            seasonal_weekly = 3 * np.sin(2 * np.pi * time / 7)
            seasonal_daily = 2 * np.sin(2 * np.pi * time / 1)
            
            # Noise
            noise = np.random.normal(0, 1, self.num_samples)
            
            # Non-linear interactions
            nonlinear = 0.01 * time * np.sin(time / 50)
            
            # Combine components
            series = trend + seasonal_yearly + seasonal_weekly + seasonal_daily + noise + nonlinear
            
            # Add occasional spikes (anomalies)
            spike_indices = np.random.choice(self.num_samples, size=int(0.01 * self.num_samples), replace=False)
            series[spike_indices] += np.random.normal(10, 3, len(spike_indices))
            
            data[f'feature_{i+1}'] = series
        
        # Add cross-feature dependencies
        if self.num_features >= 2:
            data['feature_2'] = data['feature_2'] + 0.3 * data['feature_1']
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.date_range(start='2020-01-01', periods=self.num_samples, freq='H')
        
        return df
    
    def load_real_dataset(self, dataset_name: str = 'energy') -> pd.DataFrame:
        """Load real-world datasets for advanced analysis"""
        # Placeholder for real dataset loading
        # In practice, load from UCI, Kaggle, or other sources
        print(f"Loading {dataset_name} dataset...")
        return self.generate_synthetic_data()  # Fallback to synthetic


class TimeSeriesDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for time series sequences"""
    
    def __init__(self, data: np.ndarray, seq_length: int, forecast_horizon: int):
        self.data = torch.FloatTensor(data)
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        
    def __len__(self):
        return len(self.data) - self.seq_length - self.forecast_horizon + 1
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length:idx + self.seq_length + self.forecast_horizon]
        return x, y