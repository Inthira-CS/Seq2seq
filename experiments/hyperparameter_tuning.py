"""Hyperparameter optimization using Optuna"""
import sys
import os

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import optuna
import torch
import torch.nn as nn
from models.seq2seq import Seq2SeqAttention
from utils.trainer import Seq2SeqTrainer

# ... rest of your code

class HyperparameterOptimizer:
    """Optuna-based hyperparameter optimization"""
    
    def __init__(self, train_loader, val_loader, device, num_features):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_features = num_features
        self.best_params = None
        
    def objective(self, trial):
        """Objective function for Optuna"""
        
        # Hyperparameter search space
        hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
        num_layers = trial.suggest_int('num_layers', 1, 3)
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        lr = trial.suggest_loguniform('lr', 1e-4, 1e-2)
        attention_type = trial.suggest_categorical('attention_type', ['bahdanau', 'luong'])
        
        # Create model
        model = Seq2SeqAttention(
            input_dim=self.num_features,
            hidden_dim=hidden_dim,
            output_dim=self.num_features,
            num_layers=num_layers,
            dropout=dropout,
            attention_type=attention_type
        )
        
        # Create trainer
        trainer = Seq2SeqTrainer(model, self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Train for limited epochs
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        for epoch in range(30):  # Max 30 epochs for tuning
            train_loss = trainer.train_epoch(self.train_loader, optimizer, criterion)
            val_loss = trainer.validate(self.val_loader, criterion)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                break
            
            # Report intermediate value for pruning
            trial.report(val_loss, epoch)
            
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        return best_val_loss
    
    def optimize(self, n_trials: int = 50):
        """Run optimization"""
        print("\n" + "=" * 80)
        print("HYPERPARAMETER OPTIMIZATION")
        print("=" * 80)
        print(f"Running {n_trials} trials with Optuna...")
        
        study = optuna.create_study(
            direction='minimize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        
        study.optimize(self.objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params = study.best_params
        
        print("\n" + "=" * 80)
        print("OPTIMIZATION RESULTS")
        print("=" * 80)
        print(f"Best validation loss: {study.best_value:.6f}")
        print("\nBest hyperparameters:")
        for key, value in self.best_params.items():
            print(f"  {key}: {value}")
        print("=" * 80)
        
        return self.best_params, study