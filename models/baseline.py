"""Baseline models for comparison"""
import torch
import torch.nn as nn
import numpy as np

# Optional imports with fallback
try:
    from statsmodels.tsa.arima.model import ARIMA
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False
    ARIMA = None

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    Prophet = None


class VanillaLSTM(nn.Module):
    """Baseline LSTM without attention"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int, dropout: float, forecast_horizon: int):
        super(VanillaLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.forecast_horizon = forecast_horizon
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim, output_dim * forecast_horizon)
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, input_dim)
        Returns:
            output: (batch_size, forecast_horizon, output_dim)
        """
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        output = self.fc(last_hidden)
        batch_size = x.size(0)
        output = output.view(batch_size, self.forecast_horizon, -1)
        return output


class ARIMABaseline:
    """ARIMA baseline for comparison (requires statsmodels)"""
    
    def __init__(self, order=(1, 1, 1)):
        if not ARIMA_AVAILABLE:
            print("Warning: statsmodels not installed. ARIMA will not work.")
            print("Install with: pip install statsmodels")
        self.order = order
        self.models = []
        
    def fit(self, train_data: np.ndarray):
        """Fit ARIMA model for each feature"""
        if not ARIMA_AVAILABLE:
            print("ARIMA not available - skipping fit")
            return
            
        num_features = train_data.shape[1]
        self.models = []
        
        for i in range(num_features):
            try:
                model = ARIMA(train_data[:, i], order=self.order)
                model_fit = model.fit()
                self.models.append(model_fit)
            except Exception as e:
                print(f"ARIMA fitting failed for feature {i}: {e}")
                self.models.append(None)
    
    def predict(self, steps: int) -> np.ndarray:
        """Generate forecasts"""
        if not ARIMA_AVAILABLE or not self.models:
            print("ARIMA not available - returning zeros")
            return np.zeros((steps, 5))  # Assume 5 features
            
        predictions = []
        for model in self.models:
            if model is not None:
                try:
                    forecast = model.forecast(steps=steps)
                    predictions.append(forecast)
                except Exception as e:
                    print(f"Forecast failed: {e}")
                    predictions.append(np.zeros(steps))
            else:
                predictions.append(np.zeros(steps))
        
        return np.array(predictions).T