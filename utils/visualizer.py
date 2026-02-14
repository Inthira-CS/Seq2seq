import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import List
import os

class AttentionVisualizer:
    """Visualize attention weights and model predictions"""
    
    def __init__(self, save_dir: str = 'outputs/plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        sns.set_style('whitegrid')
        
    def plot_attention_heatmap(self, attention_weights: torch.Tensor, 
                              sample_idx: int = 0, save_name: str = 'attention_heatmap.png'):
        """
        Plot attention heatmap for a single sequence
        
        Args:
            attention_weights: List of attention weights for each decoding step
            sample_idx: Which sample from batch to visualize
        """
        # Convert to numpy and select sample
        if isinstance(attention_weights, list):
            # Stack all time steps: (forecast_horizon, batch_size, seq_len)
            attention_matrix = torch.stack(attention_weights).cpu().numpy()
            attention_matrix = attention_matrix[:, sample_idx, :]  # (forecast_horizon, seq_len)
        else:
            attention_matrix = attention_weights.cpu().numpy()
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(attention_matrix, cmap='YlOrRd', cbar_kws={'label': 'Attention Weight'})
        plt.xlabel('Encoder Time Steps (Input Sequence)', fontsize=12)
        plt.ylabel('Decoder Time Steps (Forecast Horizon)', fontsize=12)
        plt.title('Attention Weights Heatmap\nShows which past time steps influence future predictions', 
                  fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Attention heatmap saved to {save_path}")
    
    def plot_multiple_attention_heatmaps(self, attention_weights_list: List, 
                                        num_samples: int = 3,
                                        save_name: str = 'attention_comparison.png'):
        """Plot multiple attention heatmaps side by side"""
        num_samples = min(num_samples, len(attention_weights_list))
        
        fig, axes = plt.subplots(1, num_samples, figsize=(6 * num_samples, 6))
        if num_samples == 1:
            axes = [axes]
        
        for idx, attention in enumerate(attention_weights_list[:num_samples]):
            if isinstance(attention, list):
                attention_matrix = torch.stack(attention).cpu().numpy()
                attention_matrix = attention_matrix[:, 0, :]  # First sample in batch
            else:
                attention_matrix = attention.cpu().numpy()
            
            sns.heatmap(attention_matrix, ax=axes[idx], cmap='YlOrRd', 
                       cbar_kws={'label': 'Attention'})
            axes[idx].set_xlabel('Input Time Steps')
            axes[idx].set_ylabel('Output Time Steps')
            axes[idx].set_title(f'Sample {idx + 1}')
        
        plt.suptitle('Attention Patterns Across Different Test Sequences', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Multiple attention heatmaps saved to {save_path}")
    
    def plot_predictions(self, predictions: np.ndarray, targets: np.ndarray,
                        feature_idx: int = 0, num_samples: int = 3,
                        save_name: str = 'predictions.png'):
        """Plot predicted vs actual values"""
        num_samples = min(num_samples, predictions.shape[0])
        
        fig, axes = plt.subplots(num_samples, 1, figsize=(15, 4 * num_samples))
        if num_samples == 1:
            axes = [axes]
        
        for i in range(num_samples):
            pred = predictions[i, :, feature_idx]
            target = targets[i, :, feature_idx]
            time_steps = np.arange(len(pred))
            
            axes[i].plot(time_steps, target, 'o-', label='Actual', linewidth=2, markersize=6)
            axes[i].plot(time_steps, pred, 's-', label='Predicted', linewidth=2, markersize=6)
            axes[i].fill_between(time_steps, target, pred, alpha=0.2)
            axes[i].set_xlabel('Forecast Horizon', fontsize=11)
            axes[i].set_ylabel('Value', fontsize=11)
            axes[i].set_title(f'Sample {i + 1}: Forecast vs Actual', fontsize=12, fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Predictions plot saved to {save_path}")
    
    def plot_training_curves(self, train_losses: List[float], val_losses: List[float],
                           save_name: str = 'training_curves.png'):
        """Plot training and validation loss curves"""
        plt.figure(figsize=(12, 6))
        epochs = range(1, len(train_losses) + 1)
        
        plt.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2)
        plt.plot(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training and Validation Loss Over Time', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Training curves saved to {save_path}")
    
    def plot_attention_interpretation(self, attention_weights: torch.Tensor,
                                     input_timestamps: List[str],
                                     save_name: str = 'attention_interpretation.png'):
        """
        Detailed interpretation of which historical points are most important
        for each future prediction
        """
        if isinstance(attention_weights, list):
            attention_matrix = torch.stack(attention_weights).cpu().numpy()
            attention_matrix = attention_matrix[:, 0, :]  # First sample
        else:
            attention_matrix = attention_weights.cpu().numpy()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Heatmap
        sns.heatmap(attention_matrix, ax=ax1, cmap='YlOrRd', 
                   cbar_kws={'label': 'Attention Weight'})
        ax1.set_xlabel('Historical Time Steps', fontsize=12)
        ax1.set_ylabel('Future Predictions', fontsize=12)
        ax1.set_title('Attention Weight Distribution', fontsize=13, fontweight='bold')
        
        # Average attention per input position
        avg_attention = attention_matrix.mean(axis=0)
        positions = np.arange(len(avg_attention))
        
        ax2.bar(positions, avg_attention, color='coral', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Historical Time Steps', fontsize=12)
        ax2.set_ylabel('Average Attention Weight', fontsize=12)
        ax2.set_title('Which Past Time Steps Matter Most?\n(Higher = More Important)', 
                     fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Attention interpretation saved to {save_path}")
        
        # Print top-k most important time steps
        top_k = 5
        top_indices = np.argsort(avg_attention)[-top_k:][::-1]
        print(f"\nTop {top_k} Most Important Historical Time Steps:")
        for rank, idx in enumerate(top_indices, 1):
            print(f"  {rank}. Time step {idx}: {avg_attention[idx]:.4f}")
    
    def plot_forecast_horizons_comparison(self, results_by_horizon: dict,
                                         save_name: str = 'horizon_comparison.png'):
        """Compare model performance across different forecast horizons"""
        horizons = sorted(results_by_horizon.keys())
        mae_values = [results_by_horizon[h]['MAE'] for h in horizons]
        rmse_values = [results_by_horizon[h]['RMSE'] for h in horizons]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        horizon_labels = [f"h={h}" for h in horizons]
        x = np.arange(len(horizons))
        
        ax1.plot(x, mae_values, 'o-', linewidth=2, markersize=8, color='steelblue')
        ax1.set_xlabel('Forecast Horizon', fontsize=12)
        ax1.set_ylabel('MAE', fontsize=12)
        ax1.set_title('MAE vs Forecast Horizon', fontsize=13, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(horizon_labels)
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(x, rmse_values, 's-', linewidth=2, markersize=8, color='coral')
        ax2.set_xlabel('Forecast Horizon', fontsize=12)
        ax2.set_ylabel('RMSE', fontsize=12)
        ax2.set_title('RMSE vs Forecast Horizon', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(horizon_labels)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Horizon comparison saved to {save_path}")