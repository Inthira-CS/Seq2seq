import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple
import os

class Seq2SeqTrainer:
    """Training pipeline for Seq2Seq models with cross-validation"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, train_loader, optimizer, criterion, teacher_forcing_ratio=0.5):
        """Train for one epoch"""
        self.model.train()
        epoch_loss = 0
        
        for batch_idx, (src, tgt) in enumerate(train_loader):
            src, tgt = src.to(self.device), tgt.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output, _ = self.model(src, tgt, teacher_forcing_ratio)
            
            # Calculate loss
            loss = criterion(output, tgt)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
        
        return epoch_loss / len(train_loader)
    
    def validate(self, val_loader, criterion):
        """Validate the model"""
        self.model.eval()
        epoch_loss = 0
        
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(self.device), tgt.to(self.device)
                
                # Forward pass without teacher forcing
                output, _ = self.model(src, tgt, teacher_forcing_ratio=0.0)
                
                loss = criterion(output, tgt)
                epoch_loss += loss.item()
        
        return epoch_loss / len(val_loader)
    
    def train(self, train_loader, val_loader, optimizer, criterion, 
              num_epochs: int, early_stopping_patience: int = 15,
              save_path: str = 'best_model.pth'):
        """Complete training loop with early stopping"""
        best_val_loss = float('inf')
        patience_counter = 0
        
        print("\nStarting training...")
        print("=" * 80)
        
        for epoch in range(num_epochs):
            # Adjust teacher forcing ratio (decrease over time)
            teacher_forcing_ratio = max(0.5 - (epoch / num_epochs) * 0.3, 0.2)
            
            train_loss = self.train_epoch(train_loader, optimizer, criterion, teacher_forcing_ratio)
            val_loss = self.validate(val_loader, criterion)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Epoch {epoch+1:03d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"TF Ratio: {teacher_forcing_ratio:.2f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, save_path)
                print(f"✓ Model saved (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        if os.path.exists(save_path):
            checkpoint = torch.load(save_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"\nBest model loaded from epoch {checkpoint['epoch']+1}")
        
        print("=" * 80)


class RollingWindowCV:
    """Rolling window cross-validation for time series"""
    
    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits
        
    def split(self, data: np.ndarray, train_ratio: float = 0.7):
        """Generate train/val splits using rolling window"""
        n_samples = len(data)
        test_size = int(n_samples * (1 - train_ratio))
        
        splits = []
        for i in range(self.n_splits):
            # Expanding window approach
            train_end = int(n_samples * train_ratio) + i * (test_size // self.n_splits)
            val_end = train_end + (test_size // self.n_splits)
            
            if val_end > n_samples:
                break
                
            train_indices = np.arange(0, train_end)
            val_indices = np.arange(train_end, min(val_end, n_samples))
            
            splits.append((train_indices, val_indices))
        
        return splits
    
    def cross_validate(self, model_class, data: np.ndarray, config, device):
        """Perform cross-validation and return average metrics"""
        splits = self.split(data)
        cv_scores = []
        
        print(f"\nPerforming {len(splits)}-fold Rolling Window Cross-Validation")
        print("=" * 80)
        
        for fold, (train_idx, val_idx) in enumerate(splits):
            print(f"\nFold {fold + 1}/{len(splits)}")
            print(f"Train size: {len(train_idx)}, Val size: {len(val_idx)}")
            
            # Create data loaders for this fold
            # (This is simplified - in practice, create proper DataLoaders)
            train_data = data[train_idx]
            val_data = data[val_idx]
            
            # Initialize model
            model = model_class(
                input_dim=config.NUM_FEATURES,
                hidden_dim=config.HIDDEN_DIM,
                output_dim=config.NUM_FEATURES,
                num_layers=config.NUM_LAYERS,
                dropout=config.DROPOUT,
                attention_type=config.ATTENTION_TYPE
            )
            
            # Train model (simplified - would need proper implementation)
            # cv_scores.append(validation_score)
            
        return np.mean(cv_scores) if cv_scores else None