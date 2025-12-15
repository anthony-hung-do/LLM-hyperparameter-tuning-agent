import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import optuna
import json
import logging
from typing import Dict, Any

# Add project root to path (output/ is a child of project root)
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from data.code module
from data.code import tilt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_optimizer(optimizer_name: str, model: nn.Module, learning_rate: float):
    """Create optimizer based on name."""
    if optimizer_name == 'adam':
        return optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'adamw':
        return optim.AdamW(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'sgd':
        return optim.SGD(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

def create_scheduler(scheduler_name: str, optimizer, steps: int):
    """Create learning rate scheduler based on name."""
    if scheduler_name == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=steps)
    elif scheduler_name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    elif scheduler_name == 'exponential':
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

def train_model(hyperparameters: Dict[str, Any]) -> float:
    """
    Train model with given hyperparameters.
    Returns validation loss or performance metric.
    """
    try:
        # Instantiate model (replace with appropriate model initialization)
        config = tilt.T5ForConditionalGeneration.config_class()
        model = tilt.T5ForConditionalGeneration(config)

        # Create optimizer
        optimizer = create_optimizer(
            hyperparameters['optimizer'], 
            model, 
            hyperparameters['learning_rate']
        )

        # Create scheduler 
        scheduler = create_scheduler(
            hyperparameters['scheduler'], 
            optimizer, 
            hyperparameters['steps']
        )

        # Placeholder training loop
        for epoch in range(5):  # Fixed number of epochs for demonstration
            # Actual training would involve real data loading and processing
            model.train()
            
            # Forward pass
            loss = torch.tensor(0.0)  # Placeholder loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        # Return validation performance metric
        return float(loss.item())

    except Exception as e:
        logger.error(f"Training error: {e}")
        return float('inf')

def objective(trial: optuna.Trial) -> float:
    """Optuna objective function for hyperparameter optimization"""
    hyperparameters = {
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
        'learning_rate': trial.suggest_loguniform('learning_rate', 1e-5, 1e-2),
        'scheduler': trial.suggest_categorical('scheduler', ['step', 'cosine', 'exponential']),
        'steps': trial.suggest_int('steps', 10, 100),
        'optimizer': trial.suggest_categorical('optimizer', ['adam', 'adamw', 'sgd'])
    }

    return train_model(hyperparameters)

def main():
    """Main hyperparameter optimization function"""
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=50)

    # Log and save best hyperparameters
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value: {study.best_value}")
    logger.info(f"Best hyperparameters: {study.best_params}")

    # Save best hyperparameters to JSON
    output_path = Path(__file__).parent / 'best_hyperparameters.json'
    with open(output_path, 'w') as f:
        json.dump(study.best_params, f, indent=4)

    logger.info(f"Best hyperparameters saved to {output_path}")

if __name__ == '__main__':
    main()