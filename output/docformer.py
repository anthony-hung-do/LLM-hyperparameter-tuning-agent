import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import json
import logging
import optuna
from optuna.trial import Trial
from optuna.study import Study
import warnings

warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.code import docformer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DummyDataset(TensorDataset):
    """Dummy dataset for testing the model with hyperparameter tuning."""
    def __init__(self, batch_size=32, seq_length=512, num_samples=100):
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.num_samples = num_samples
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return {
            'resized_scaled_img': torch.randn(3, 224, 224),
            'input_ids': torch.randint(0, 30522, (self.seq_length,)),
            'x_features': torch.randn(self.seq_length, 8),
            'y_features': torch.randn(self.seq_length, 8),
        }

def create_dummy_dataloader(batch_size, seq_length, num_samples=100):
    """Create a dummy dataloader for testing."""
    dataset = DummyDataset(batch_size=batch_size, seq_length=seq_length, num_samples=num_samples)
    
    def collate_fn(batch):
        return {
            'resized_scaled_img': torch.stack([item['resized_scaled_img'] for item in batch]),
            'input_ids': torch.stack([item['input_ids'] for item in batch]),
            'x_features': torch.stack([item['x_features'] for item in batch]),
            'y_features': torch.stack([item['y_features'] for item in batch]),
        }
    
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

def create_config(hyperparams):
    """Create model configuration from hyperparameters."""
    config = {
        'hidden_size': hyperparams['hidden_dim'],
        'num_hidden_layers': hyperparams['encoder_layers'],
        'num_attention_heads': hyperparams['num_attention_heads'],
        'intermediate_ff_size_factor': 4,
        'hidden_dropout_prob': hyperparams['dropout'],
        'layer_norm_eps': 1e-12,
        'max_position_embeddings': hyperparams['sequence_length'],
        'max_2d_position_embeddings': 1024,
        'coordinate_size': 128,
        'shape_size': 128,
        'max_relative_positions': 128,
    }
    return config

def train_epoch(model, train_loader, optimizer, device, gradient_clip):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    batch_count = 0
    
    for batch_idx, batch in enumerate(train_loader):
        try:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            optimizer.zero_grad()
            
            output = model(batch)
            
            loss = output.mean()
            
            loss.backward()
            
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        except Exception as e:
            logger.warning(f"Error in batch {batch_idx}: {str(e)}")
            continue
    
    avg_loss = total_loss / max(batch_count, 1)
    return avg_loss

def validate(model, val_loader, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    batch_count = 0
    
    with torch.no_grad():
        for batch in val_loader:
            try:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                output = model(batch)
                loss = output.mean()
                
                total_loss += loss.item()
                batch_count += 1
            
            except Exception as e:
                logger.warning(f"Error during validation: {str(e)}")
                continue
    
    avg_loss = total_loss / max(batch_count, 1)
    return avg_loss

def train_model(hyperparams, device, num_epochs=2):
    """Train model with given hyperparameters."""
    try:
        logger.info(f"Training with hyperparameters: {hyperparams}")
        
        config = create_config(hyperparams)
        model = docformer.DocFormer(config)
        model = model.to(device)
        
        train_loader = create_dummy_dataloader(
            batch_size=hyperparams['batch_size'],
            seq_length=hyperparams['sequence_length'],
            num_samples=50
        )
        val_loader = create_dummy_dataloader(
            batch_size=hyperparams['batch_size'],
            seq_length=hyperparams['sequence_length'],
            num_samples=10
        )
        
        optimizer = optim.AdamW(
            model.parameters(),
            lr=hyperparams['learning_rate'],
            weight_decay=hyperparams['weight_decay']
        )
        
        total_steps = len(train_loader) * num_epochs
        warmup_steps = hyperparams['warmup_steps']
        
        scheduler = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup_steps
        )
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            
            train_loss = train_epoch(model, train_loader, optimizer, device, hyperparams['gradient_clip'])
            val_loss = validate(model, val_loader, device)
            
            if epoch < warmup_steps:
                scheduler.step()
            
            logger.info(f"Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        return best_val_loss
    
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        return float('inf')

def objective(trial: Trial) -> float:
    """Optuna objective function."""
    try:
        hyperparams = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'dropout': trial.suggest_float('dropout', 0.1, 0.5),
            'weight_decay': trial.suggest_float('weight_decay', 0.0, 0.1),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
            'sequence_length': trial.suggest_categorical('sequence_length', [256, 384, 512]),
            'encoder_layers': trial.suggest_int('encoder_layers', 2, 6),
            'hidden_dim': trial.suggest_categorical('hidden_dim', [256, 512, 768]),
            'num_attention_heads': trial.suggest_categorical('num_attention_heads', [4, 8, 12]),
            'gradient_clip': trial.suggest_float('gradient_clip', 0.0, 2.0),
            'warmup_steps': trial.suggest_int('warmup_steps', 0, 500),
        }
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        
        val_loss = train_model(hyperparams, device, num_epochs=2)
        
        return val_loss
    
    except Exception as e:
        logger.error(f"Error in objective function: {str(e)}")
        return float('inf')

def main():
    """Main function to run hyperparameter tuning."""
    logger.info("Starting hyperparameter tuning for DocFormer")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler
    )
    
    logger.info("Starting optimization...")
    study.optimize(objective, n_trials=5, show_progress_bar=True)
    
    best_trial = study.best_trial
    logger.info(f"Best trial value: {best_trial.value}")
    logger.info(f"Best hyperparameters: {best_trial.params}")
    
    output_dir = Path(__file__).parent
    best_params_file = output_dir / 'best_hyperparameters.json'
    
    best_params = best_trial.params
    best_params['best_val_loss'] = best_trial.value
    
    with open(best_params_file, 'w') as f:
        json.dump(best_params, f, indent=4)
    
    logger.info(f"Best hyperparameters saved to {best_params_file}")
    
    trials_df = study.trials_dataframe()
    trials_file = output_dir / 'optimization_trials.csv'
    trials_df.to_csv(trials_file, index=False)
    logger.info(f"Trials saved to {trials_file}")

if __name__ == '__main__':
    main()