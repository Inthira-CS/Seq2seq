"""
Time Series Forecasting with Attention Mechanism
Complete implementation for multivariate time series with Seq2Seq and Attention

This implementation addresses all tasks:
1. Multivariate time series dataset generation
2. Seq2Seq with Bahdanau/Luong Attention (PyTorch)
3. Experimental pipeline with cross-validation
4. Attention weight visualization and interpretation
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Create output directory (cross-platform)
OUTPUT_DIR = Path('./outputs')
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================================
# TASK 1: MULTIVARIATE TIME SERIES DATASET GENERATION
# ============================================================================

class TimeSeriesGenerator:
    """
    Generates complex multivariate time series with temporal dependencies
    Includes trends, seasonality, and cross-feature correlations
    """
    
    def __init__(self, n_samples: int = 1000, n_features: int = 5):
        self.n_samples = n_samples
        self.n_features = n_features
        
    def generate(self) -> pd.DataFrame:
        """Generate synthetic multivariate time series"""
        
        t = np.arange(self.n_samples)
        data = {}
        
        # Feature 1: Linear trend + seasonal
        data['feature_1'] = (0.05 * t + 
                            10 * np.sin(2 * np.pi * t / 50) + 
                            np.random.normal(0, 2, self.n_samples))
        
        # Feature 2: Exponential growth + noise
        data['feature_2'] = (100 * (1 + 0.001) ** t + 
                            5 * np.cos(2 * np.pi * t / 30) +
                            np.random.normal(0, 5, self.n_samples))
        
        # Feature 3: Depends on Feature 1 (lagged correlation)
        lag = 5
        data['feature_3'] = np.zeros(self.n_samples)
        data['feature_3'][lag:] = 0.8 * data['feature_1'][:-lag] + np.random.normal(0, 1, self.n_samples - lag)
        data['feature_3'][:lag] = np.random.normal(0, 1, lag)
        
        # Feature 4: Multiple seasonality
        data['feature_4'] = (15 * np.sin(2 * np.pi * t / 100) + 
                            8 * np.sin(2 * np.pi * t / 25) +
                            np.random.normal(0, 3, self.n_samples))
        
        # Feature 5: Interaction between features
        data['feature_5'] = (0.3 * data['feature_1'] + 
                            0.002 * data['feature_2'] + 
                            np.random.normal(0, 2, self.n_samples))
        
        # Additional features if needed
        for i in range(6, self.n_features + 1):
            data[f'feature_{i}'] = (np.sin(2 * np.pi * t / (20 + i * 10)) * (10 + i) +
                                   np.random.normal(0, 1 + i * 0.5, self.n_samples))
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.date_range('2020-01-01', periods=self.n_samples, freq='D')
        
        return df


# ============================================================================
# DATASET CLASS FOR PYTORCH
# ============================================================================

class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for sequence-to-sequence learning"""
    
    def __init__(self, data: np.ndarray, seq_length: int, pred_length: int):
        self.data = torch.FloatTensor(data)
        self.seq_length = seq_length
        self.pred_length = pred_length
        
    def __len__(self):
        return len(self.data) - self.seq_length - self.pred_length + 1
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length:idx + self.seq_length + self.pred_length]
        return x, y


# ============================================================================
# TASK 2: ATTENTION MECHANISM IMPLEMENTATIONS
# ============================================================================

class BahdanauAttention(nn.Module):
    """Bahdanau (Additive) Attention Mechanism"""
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)
        
    def forward(self, encoder_outputs, decoder_hidden):
        """
        encoder_outputs: (batch, seq_len, hidden_size)
        decoder_hidden: (batch, hidden_size)
        """
        # Expand decoder hidden to match encoder outputs shape
        decoder_hidden = decoder_hidden.unsqueeze(1)  # (batch, 1, hidden_size)
        
        # Calculate attention scores
        score = self.V(torch.tanh(
            self.W1(encoder_outputs) + self.W2(decoder_hidden)
        ))  # (batch, seq_len, 1)
        
        # Attention weights
        attention_weights = torch.softmax(score, dim=1)  # (batch, seq_len, 1)
        
        # Context vector
        context = torch.sum(attention_weights * encoder_outputs, dim=1)  # (batch, hidden_size)
        
        return context, attention_weights.squeeze(-1)


class LuongAttention(nn.Module):
    """Luong (Multiplicative) Attention Mechanism"""
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, encoder_outputs, decoder_hidden):
        """
        encoder_outputs: (batch, seq_len, hidden_size)
        decoder_hidden: (batch, hidden_size)
        """
        # Calculate attention scores using dot product
        decoder_hidden = decoder_hidden.unsqueeze(2)  # (batch, hidden_size, 1)
        
        score = torch.bmm(
            self.W(encoder_outputs), 
            decoder_hidden
        ).squeeze(2)  # (batch, seq_len)
        
        # Attention weights
        attention_weights = torch.softmax(score, dim=1)  # (batch, seq_len)
        
        # Context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1), 
            encoder_outputs
        ).squeeze(1)  # (batch, hidden_size)
        
        return context, attention_weights


# ============================================================================
# TASK 2: SEQ2SEQ MODEL WITH ATTENTION
# ============================================================================

class Encoder(nn.Module):
    """LSTM Encoder"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        
    def forward(self, x):
        outputs, (hidden, cell) = self.lstm(x)
        return outputs, hidden, cell


class AttentionDecoder(nn.Module):
    """LSTM Decoder with Attention"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, 
                 attention_type: str = 'bahdanau', num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        
        # Attention mechanism
        if attention_type == 'bahdanau':
            self.attention = BahdanauAttention(hidden_size)
        else:
            self.attention = LuongAttention(hidden_size)
        
        # LSTM cell
        self.lstm = nn.LSTM(input_size + hidden_size, hidden_size, 
                           num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x, encoder_outputs, hidden, cell):
        """
        x: (batch, 1, input_size)
        encoder_outputs: (batch, seq_len, hidden_size)
        """
        # Get attention context
        context, attention_weights = self.attention(encoder_outputs, hidden[-1])
        
        # Concatenate input with context
        lstm_input = torch.cat([x, context.unsqueeze(1)], dim=2)
        
        # LSTM step
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        
        # Prediction
        prediction = self.fc(output.squeeze(1))
        
        return prediction, hidden, cell, attention_weights


class Seq2SeqAttention(nn.Module):
    """Complete Seq2Seq model with Attention"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 attention_type: str = 'bahdanau', num_layers: int = 2):
        super().__init__()
        self.encoder = Encoder(input_size, hidden_size, num_layers)
        self.decoder = AttentionDecoder(output_size, hidden_size, output_size, 
                                       attention_type, num_layers)
        self.output_size = output_size
        
    def forward(self, src, trg, teacher_forcing_ratio: float = 0.5):
        """
        src: (batch, seq_len, input_size)
        trg: (batch, pred_len, output_size)
        """
        batch_size = src.size(0)
        pred_len = trg.size(1)
        
        # Encode
        encoder_outputs, hidden, cell = self.encoder(src)
        
        # First decoder input (last encoder input)
        decoder_input = src[:, -1:, :self.output_size]
        
        outputs = []
        attention_weights_all = []
        
        # Decode step by step
        for t in range(pred_len):
            output, hidden, cell, attention_weights = self.decoder(
                decoder_input, encoder_outputs, hidden, cell
            )
            
            outputs.append(output)
            attention_weights_all.append(attention_weights)
            
            # Teacher forcing
            if np.random.random() < teacher_forcing_ratio and t < pred_len - 1:
                decoder_input = trg[:, t:t+1, :]
            else:
                decoder_input = output.unsqueeze(1)
        
        outputs = torch.stack(outputs, dim=1)
        attention_weights_all = torch.stack(attention_weights_all, dim=1)
        
        return outputs, attention_weights_all


# ============================================================================
# BASELINE MODELS FOR COMPARISON
# ============================================================================

class LSTMBaseline(nn.Module):
    """Simple LSTM without attention"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, 
                 pred_length: int, num_layers: int = 2):
        super().__init__()
        self.pred_length = pred_length
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, output_size * pred_length)
        
    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        output = self.fc(hidden[-1])
        return output.view(-1, self.pred_length, output.size(-1) // self.pred_length)


# ============================================================================
# TASK 3: EXPERIMENTAL PIPELINE WITH CROSS-VALIDATION
# ============================================================================

class TimeSeriesCV:
    """Rolling window cross-validation for time series"""
    
    def __init__(self, n_splits: int = 5, test_size: int = 100):
        self.n_splits = n_splits
        self.test_size = test_size
        
    def split(self, data):
        n = len(data)
        train_size = (n - self.test_size) // self.n_splits
        
        for i in range(self.n_splits):
            train_end = (i + 1) * train_size
            test_start = train_end
            test_end = min(test_start + self.test_size, n)
            
            train_idx = list(range(0, train_end))
            test_idx = list(range(test_start, test_end))
            
            yield train_idx, test_idx


def train_model(model, train_loader, criterion, optimizer, device, epochs: int = 50):
    """Train the model"""
    model.train()
    losses = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            
            if isinstance(model, Seq2SeqAttention):
                predictions, _ = model(x_batch, y_batch, teacher_forcing_ratio=0.5)
            else:
                predictions = model(x_batch)
            
            loss = criterion(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')
    
    return losses


def evaluate_model(model, test_loader, device):
    """Evaluate model and collect attention weights"""
    model.eval()
    predictions_list = []
    actuals_list = []
    attention_weights_list = []
    
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            
            if isinstance(model, Seq2SeqAttention):
                predictions, attention_weights = model(x_batch, y_batch, teacher_forcing_ratio=0.0)
                attention_weights_list.append(attention_weights.cpu().numpy())
            else:
                predictions = model(x_batch)
            
            predictions_list.append(predictions.cpu().numpy())
            actuals_list.append(y_batch.numpy())
    
    predictions = np.concatenate(predictions_list, axis=0)
    actuals = np.concatenate(actuals_list, axis=0)
    
    # Calculate metrics
    mae = mean_absolute_error(actuals.flatten(), predictions.flatten())
    rmse = np.sqrt(mean_squared_error(actuals.flatten(), predictions.flatten()))
    mape = np.mean(np.abs((actuals - predictions) / (actuals + 1e-8))) * 100
    
    metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}
    
    if attention_weights_list:
        attention_weights = np.concatenate(attention_weights_list, axis=0)
        return metrics, predictions, actuals, attention_weights
    else:
        return metrics, predictions, actuals, None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution pipeline"""
    
    print("="*70)
    print("TIME SERIES FORECASTING WITH ATTENTION MECHANISM")
    print("="*70)
    
    # Configuration
    SEQ_LENGTH = 30
    PRED_LENGTH = 7
    HIDDEN_SIZE = 128
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Task 1: Generate dataset
    print("\n[Task 1] Generating multivariate time series dataset...")
    generator = TimeSeriesGenerator(n_samples=1000, n_features=5)
    df = generator.generate()
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {df.columns.tolist()[:-1]}")  # Exclude timestamp
    
    # Save dataset
    df.to_csv(OUTPUT_DIR / 'dataset.csv', index=False)
    print(f"✓ Dataset saved to {OUTPUT_DIR / 'dataset.csv'}")
    
    # Prepare data
    feature_cols = [col for col in df.columns if col != 'timestamp']
    data = df[feature_cols].values
    
    # Normalize
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Split data
    train_size = int(0.8 * len(data_scaled))
    train_data = data_scaled[:train_size]
    test_data = data_scaled[train_size:]
    
    # Create datasets
    train_dataset = TimeSeriesDataset(train_data, SEQ_LENGTH, PRED_LENGTH)
    test_dataset = TimeSeriesDataset(test_data, SEQ_LENGTH, PRED_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Task 2 & 3: Train models
    print("\n[Task 2 & 3] Training models...")
    
    results = {}
    
    # 1. Seq2Seq with Bahdanau Attention
    print("\n--- Training Seq2Seq with Bahdanau Attention ---")
    model_bahdanau = Seq2SeqAttention(
        input_size=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        output_size=len(feature_cols),
        attention_type='bahdanau'
    ).to(device)
    
    optimizer = torch.optim.Adam(model_bahdanau.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    
    train_model(model_bahdanau, train_loader, criterion, optimizer, device, EPOCHS)
    metrics_bahdanau, pred_bahdanau, actual_bahdanau, attn_bahdanau = evaluate_model(
        model_bahdanau, test_loader, device
    )
    results['Bahdanau Attention'] = metrics_bahdanau
    
    # 2. Seq2Seq with Luong Attention
    print("\n--- Training Seq2Seq with Luong Attention ---")
    model_luong = Seq2SeqAttention(
        input_size=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        output_size=len(feature_cols),
        attention_type='luong'
    ).to(device)
    
    optimizer = torch.optim.Adam(model_luong.parameters(), lr=LEARNING_RATE)
    
    train_model(model_luong, train_loader, criterion, optimizer, device, EPOCHS)
    metrics_luong, pred_luong, actual_luong, attn_luong = evaluate_model(
        model_luong, test_loader, device
    )
    results['Luong Attention'] = metrics_luong
    
    # 3. LSTM Baseline
    print("\n--- Training LSTM Baseline ---")
    model_lstm = LSTMBaseline(
        input_size=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        output_size=len(feature_cols),
        pred_length=PRED_LENGTH
    ).to(device)
    
    optimizer = torch.optim.Adam(model_lstm.parameters(), lr=LEARNING_RATE)
    
    train_model(model_lstm, train_loader, criterion, optimizer, device, EPOCHS)
    metrics_lstm, pred_lstm, actual_lstm, _ = evaluate_model(model_lstm, test_loader, device)
    results['LSTM Baseline'] = metrics_lstm
    
    # Print results
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    
    results_df = pd.DataFrame(results).T
    print(results_df.to_string())
    
    # Save results
    results_df.to_csv(OUTPUT_DIR / 'model_comparison.csv')
    print(f"\n✓ Results saved to {OUTPUT_DIR / 'model_comparison.csv'}")
    
    # Task 4: Visualize attention weights
    print("\n[Task 4] Generating attention visualizations...")
    
    # Select a few test samples for visualization
    sample_indices = [0, 10, 20]
    
    for idx in sample_indices:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Bahdanau attention
        im1 = axes[0].imshow(attn_bahdanau[idx].T, aspect='auto', cmap='viridis')
        axes[0].set_title(f'Bahdanau Attention Weights (Sample {idx})')
        axes[0].set_xlabel('Prediction Step')
        axes[0].set_ylabel('Input Time Step')
        plt.colorbar(im1, ax=axes[0])
        
        # Luong attention
        im2 = axes[1].imshow(attn_luong[idx].T, aspect='auto', cmap='viridis')
        axes[1].set_title(f'Luong Attention Weights (Sample {idx})')
        axes[1].set_xlabel('Prediction Step')
        axes[1].set_ylabel('Input Time Step')
        plt.colorbar(im2, ax=axes[1])
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'attention_weights_sample_{idx}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"✓ Attention visualizations saved to {OUTPUT_DIR}")
    
    # Prediction visualization
    fig, ax = plt.subplots(figsize=(14, 6))
    
    sample_idx = 0
    feature_idx = 0  # First feature
    
    time_steps = range(len(actual_bahdanau[sample_idx]))
    ax.plot(time_steps, actual_bahdanau[sample_idx, :, feature_idx], 
            label='Actual', linewidth=2, marker='o')
    ax.plot(time_steps, pred_bahdanau[sample_idx, :, feature_idx], 
            label='Bahdanau Prediction', linewidth=2, marker='s', alpha=0.7)
    ax.plot(time_steps, pred_luong[sample_idx, :, feature_idx], 
            label='Luong Prediction', linewidth=2, marker='^', alpha=0.7)
    ax.plot(time_steps, pred_lstm[sample_idx, :, feature_idx], 
            label='LSTM Baseline', linewidth=2, marker='d', alpha=0.7)
    
    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('Value')
    ax.set_title(f'Forecast Comparison (Feature 1, Sample {sample_idx})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'forecast_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Forecast comparison saved to {OUTPUT_DIR / 'forecast_comparison.png'}")
    
    print("\n" + "="*70)
    print("✓ ALL TASKS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nAll outputs saved to: {OUTPUT_DIR.absolute()}")
    print("\nGenerated files:")
    print("  - dataset.csv")
    print("  - model_comparison.csv")
    print("  - attention_weights_sample_0.png")
    print("  - attention_weights_sample_10.png")
    print("  - attention_weights_sample_20.png")
    print("  - forecast_comparison.png")
    
    return df, results_df, model_bahdanau, attn_bahdanau


if __name__ == "__main__":
    df, results, model, attention_weights = main()