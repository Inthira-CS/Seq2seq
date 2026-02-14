import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from typing import Dict, List
import pandas as pd

class TimeSeriesEvaluator:
    """Comprehensive evaluation metrics for time series forecasting"""
    
    def __init__(self, device: torch.device):
        self.device = device
        
    def calculate_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Calculate MAE, RMSE, MAPE metrics"""
        
        mae = mean_absolute_error(targets, predictions)
        rmse = np.sqrt(mean_squared_error(targets, predictions))
        
        # MAPE with handling for zero values
        mask = targets != 0
        if mask.sum() > 0:
            mape = mean_absolute_percentage_error(targets[mask], predictions[mask]) * 100
        else:
            mape = float('inf')
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape
        }
    
    def evaluate_model(self, model, test_loader, forecast_horizon: int, 
                       scaler=None) -> Dict[str, any]:
        """Comprehensive model evaluation"""
        model.eval()
        all_predictions = []
        all_targets = []
        all_attention_weights = []
        
        with torch.no_grad():
            for src, tgt in test_loader:
                src, tgt = src.to(self.device), tgt.to(self.device)
                
                # Get predictions
                predictions, attention_weights = model.predict(src, forecast_horizon)
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(tgt.cpu().numpy())
                all_attention_weights.extend(attention_weights)
        
        # Concatenate all batches
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Inverse transform if scaler provided
        if scaler is not None:
            predictions_reshaped = predictions.reshape(-1, predictions.shape[-1])
            targets_reshaped = targets.reshape(-1, targets.shape[-1])
            
            predictions = scaler.inverse_transform(predictions_reshaped).reshape(predictions.shape)
            targets = scaler.inverse_transform(targets_reshaped).reshape(targets.shape)
        
        # Calculate metrics for each forecast horizon
        results = {}
        for h in range(forecast_horizon):
            horizon_pred = predictions[:, h, :]
            horizon_target = targets[:, h, :]
            
            metrics = self.calculate_metrics(horizon_pred, horizon_target)
            results[f'horizon_{h+1}'] = metrics
        
        # Overall metrics (average across all horizons)
        predictions_flat = predictions.reshape(-1, predictions.shape[-1])
        targets_flat = targets.reshape(-1, targets.shape[-1])
        results['overall'] = self.calculate_metrics(predictions_flat, targets_flat)
        
        return {
            'metrics': results,
            'predictions': predictions,
            'targets': targets,
            'attention_weights': all_attention_weights
        }
    
    def compare_models(self, results_dict: Dict[str, Dict]) -> pd.DataFrame:
        """Compare multiple models' performance"""
        comparison = []
        
        for model_name, results in results_dict.items():
            metrics = results['metrics']['overall']
            comparison.append({
                'Model': model_name,
                'MAE': metrics['MAE'],
                'RMSE': metrics['RMSE'],
                'MAPE': metrics['MAPE']
            })
        
        df = pd.DataFrame(comparison)
        df = df.sort_values('MAE')
        
        return df
    
    def evaluate_by_feature(self, predictions: np.ndarray, targets: np.ndarray, 
                           feature_names: List[str]) -> pd.DataFrame:
        """Evaluate performance for each feature separately"""
        num_features = predictions.shape[-1]
        results = []
        
        for i in range(num_features):
            pred_feature = predictions[:, :, i].flatten()
            target_feature = targets[:, :, i].flatten()
            
            metrics = self.calculate_metrics(pred_feature, target_feature)
            metrics['Feature'] = feature_names[i] if i < len(feature_names) else f'Feature_{i+1}'
            results.append(metrics)
        
        return pd.DataFrame(results)