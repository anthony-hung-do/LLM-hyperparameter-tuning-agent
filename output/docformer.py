import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.code import docformer

import torch
import torch.nn as nn
import torch.optim as optim
import optuna
import numpy as np
import json
import logging
from datetime import datetime
from typing import Dict, Any
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_dummy_data(batch_size, seq_len=512, num_samples=100):
    data = []
    for _ in range(num_samples):
        sample = {
            'resized_scaled_img': torch.randn(batch_size, 3, 224, 224),
            'input_ids': torch.randint(0, 30522, (batch_size, seq_len)),
            'x_features': torch.randint(0, 1000, (batch_size, seq_len, 8)),
            'y_features': torch.randint(0, 1000, (batch_size, seq_len, 8)),
            'labels': torch.randint(0, 2, (batch_size, seq_len))
        }
        data.append(sample)
    return data

def get_config(hyperparams):
    config = {
        'hidden_size': 768,
        'max_position_embeddings': hyperparams['max_position_embeddings'],
        'max_2d_position_embeddings': 1000,
        'coordinate_size': 96,
        'shape_size': 96,
        'num_hidden_layers': hyperparams['num_hidden_layers'],
        'num_attention_heads': 12,
        'intermediate_ff_size_factor': 4,
        'hidden_dropout_prob': hyperparams['dropout'],
        'layer_norm_eps': 1e-12,
        'max_relative_positions': 8,
    }
    return config

def train_epoch(model, data, criterion, optimizer, device, grad_clip):
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in data:
        try:
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items() if k != 'labels'}
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
            loss.backward()
            
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        except Exception as e:
            logger.warning(f"Error in training batch: {str(e)}")
            continue
    
    return total_loss / max(num_batches, 1)

def evaluate(model, data, criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in data:
            try:
                inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch.items() if k != 'labels'}
                labels = batch['labels'].to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
                
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                logger.warning(f"Error in evaluation batch: {str(e)}")
                continue
    
    return total_loss / max(num_batches, 1)

def train_model(hyperparams: Dict[str, Any]) -> float:
    set_seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    config = get_config(hyperparams)
    
    try:
        model = docformer.DocFormer(config)
        model = model.to(device)
        
        num_train_samples = int(hyperparams['num_pretraining_samples'])
        num_val_samples = max(10, num_train_samples // 10)
        
        train_data = create_dummy_data(
            batch_size=hyperparams['batch_size'],
            seq_len=config['max_position_embeddings'],
            num_samples=num_train_samples
        )
        val_data = create_dummy_data(
            batch_size=hyperparams['batch_size'],
            seq_len=config['max_position_embeddings'],
            num_samples=num_val_samples
        )
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=hyperparams['learning_rate'],
            weight_decay=hyperparams['weight_decay']
        )
        
        num_epochs = 3
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            train_loss = train_epoch(
                model, train_data, criterion, optimizer, device,
                hyperparams['gradient_clipping']
            )
            val_loss = evaluate(model, val_data, criterion, device)
            
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        return best_val_loss
        
    except Exception as e:
        logger.error(f"Error in training: {str(e)}")
        return float('inf')

def objective(trial: optuna.Trial) -> float:
    hyperparams = {
        'num_pretraining_samples': trial.suggest_int('num_pretraining_samples', 50, 500, step=50),
        'batch_size': trial.suggest_categorical('batch_size', [2, 4, 8]),
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-5, 1e-3),
        'num_hidden_layers': trial.suggest_int('num_hidden_layers', 2, 6),
        'dropout': trial.suggest_uniform('dropout', 0.1, 0.5),
        'masking_percentage': trial.suggest_uniform('masking_percentage', 0.1, 0.3),
        'weight_decay': trial.suggest_loguniform('weight_decay', 1e-6, 1e-2),
        'gradient_clipping': trial.suggest_uniform('gradient_clipping', 0.5, 5.0),
        'max_position_embeddings': 512,
    }
    
    logger.info(f"Trial {trial.number} - Hyperparameters: {hyperparams}")
    
    try:
        val_loss = train_model(hyperparams)
        logger.info(f"Trial {trial.number} - Validation Loss: {val_loss:.4f}")
        return val_loss
    except Exception as e:
        logger.error(f"Trial {trial.number} failed with error: {str(e)}")
        return float('inf')

def save_best_hyperparameters(study: optuna.Study, output_path: str):
    best_params = study.best_params
    best_value = study.best_value
    
    results = {
        'best_hyperparameters': best_params,
        'best_validation_loss': best_value,
        'n_trials': len(study.trials),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    logger.info(f"Best hyperparameters saved to {output_path}")
    logger.info(f"Best validation loss: {best_value:.4f}")
    logger.info(f"Best hyperparameters: {best_params}")

def main():
    set_seed(42)
    
    output_dir = Path(__file__).parent
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Starting hyperparameter optimization for DocFormer...")
    
    study = optuna.create_study(
        direction='minimize',
        study_name='docformer_hyperparameter_tuning',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    
    n_trials = 20
    logger.info(f"Running {n_trials} trials...")
    
    study.optimize(objective, n_trials=n_trials, timeout=None)
    
    output_path = output_dir / 'best_hyperparameters.json'
    save_best_hyperparameters(study, str(output_path))
    
    logger.info("Optimization completed!")
    
    logger.info("\nTop 5 trials:")
    for i, trial in enumerate(study.best_trials[:5]):
        logger.info(f"{i+1}. Trial {trial.number}: Loss={trial.value:.4f}, Params={trial.params}")

if __name__ == '__main__':
    main()
```