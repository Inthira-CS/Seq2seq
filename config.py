"""Configuration settings for time series forecasting"""
import torch

class Config:
    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Random seeds for reproducibility
    RANDOM_SEED = 42
    
    # Dataset parameters
    NUM_FEATURES = 5  # Multivariate (minimum 5 features)
    SEQUENCE_LENGTH = 60  # Input sequence length (lookback window)
    FORECAST_HORIZONS = [1, 5, 10]  # Multiple forecast horizons
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Model architecture
    HIDDEN_DIM = 128
    NUM_LAYERS = 2
    DROPOUT = 0.2
    ATTENTION_TYPE = 'bahdanau'  # 'bahdanau' or 'luong'
    
    # Training parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 15
    
    # Cross-validation
    N_SPLITS = 5  # Rolling window cross-validation
    
    # Hyperparameter tuning
    OPTUNA_TRIALS = 50
    
    # Output paths
    OUTPUT_DIR = 'outputs'
    MODEL_DIR = f'{OUTPUT_DIR}/models'
    PLOT_DIR = f'{OUTPUT_DIR}/plots'
    REPORT_DIR = f'{OUTPUT_DIR}/reports'