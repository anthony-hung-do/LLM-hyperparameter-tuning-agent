import sys
from pathlib import Path

# Add project root to path (output/ is a child of project root)
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Now import from data.code
from data.code import beit

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import json
import logging
from datetime import datetime
from typing import Dict, Any, Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hyperparameter_tuning.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class TrainerConfig:
    """Configuration for training"""
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_epochs = 5
        self.batch_size = 32
        self.img_size = 224
        self.num_classes = 10
        self.seed = 42


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dummy_data(batch_size: int = 32, num_samples: int = 100, img_size: int = 224) -> Tuple[DataLoader, DataLoader]:
    """Create dummy dataset for testing"""
    X_train = torch.randn(num_samples, 3, img_size, img_size)
    y_train = torch.randint(0, 10, (num_samples,))
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    X_val = torch.randn(num_samples // 2, 3, img_size, img_size)
    y_val = torch.randint(0, 10, (num_samples // 2,))
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


def apply_label_smoothing(targets: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    """Apply label smoothing to targets"""
    confidence = 1.0 - smoothing
    smooth_label = smoothing / num_classes
    targets_smooth = torch.ones_like(targets).unsqueeze(1) * smooth_label
    targets_smooth.scatter_(1, targets.unsqueeze(1), confidence)
    return targets_smooth


def train_epoch(model: nn.Module, train_loader: DataLoader, optimizer: optim.Optimizer, 
                criterion: nn.Module, config: TrainerConfig, label_smoothing: float, 
                gradient_clip: float) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (images, targets) in enumerate(train_loader):
        images, targets = images.to(config.device), targets.to(config.device)
        
        # Apply label smoothing
        if label_smoothing > 0:
            targets = apply_label_smoothing(targets, config.num_classes, label_smoothing)
            loss = criterion(model(images), targets)
        else:
            loss = criterion(model(images), targets)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Apply gradient clipping
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        
        optimizer.step()
        total_loss += loss.item()
    
    return total_loss / len(train_loader)


def validate(model: nn.Module, val_loader: DataLoader, criterion: nn.Module, 
             config: TrainerConfig) -> Tuple[float, float]:
    """Validate model"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(config.device), targets.to(config.device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    return avg_loss, accuracy


def create_optimizer(model: nn.Module, hyperparams: Dict[str, Any]) -> optim.Optimizer:
    """Create optimizer with layer-wise learning rate decay"""
    lr = hyperparams['learning_rate']
    weight_decay = hyperparams['weight_decay']
    layer_decay = hyperparams['layer_wise_lr_decay']
    
    param_groups = []
    
    if hasattr(model, 'blocks'):
        # Add layer-wise learning rate decay
        num_layers = len(model.blocks)
        for layer_id, layer in enumerate(model.blocks):
            layer_lr = lr * (layer_decay ** (num_layers - layer_id - 1))
            param_groups.append({
                'params': layer.parameters(),
                'lr': layer_lr,
                'weight_decay': weight_decay
            })
        
        # Add other parameters
        other_params = []
        for name, param in model.named_parameters():
            if not any(name.startswith(f'blocks.{i}') for i in range(num_layers)):
                other_params.append(param)
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': lr,
                'weight_decay': weight_decay
            })
        
        return optim.AdamW(param_groups)
    else:
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def train_model(hyperparams: Dict[str, Any], config: TrainerConfig, trial: optuna.Trial = None) -> float:
    """Train model with given hyperparameters and return validation accuracy"""
    logger.info(f"Training with hyperparameters: {hyperparams}")
    
    try:
        # Create model
        model = beit.beit_base_patch16_224(
            drop_rate=hyperparams['dropout'],
            attn_drop_rate=hyperparams['dropout'],
            drop_path_rate=hyperparams['stochastic_depth'],
            num_classes=config.num_classes
        )
        model = model.to(config.device)
        
        # Create data loaders
        train_loader, val_loader = create_dummy_data(
            batch_size=config.batch_size,
            num_samples=100,
            img_size=config.img_size
        )
        
        # Create optimizer and criterion
        optimizer = create_optimizer(model, hyperparams)
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0.0
        patience = 3
        patience_counter = 0
        
        # Training loop
        for epoch in range(config.num_epochs):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, config,
                hyperparams['label_smoothing'],
                hyperparams['gradient_clipping']
            )
            
            val_loss, val_acc = validate(model, val_loader, criterion, config)
            
            logger.info(f"Epoch {epoch+1}/{config.num_epochs} - "
                       f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                logger.info("Early stopping triggered")
                break
            
            # Report intermediate value for pruning
            if trial is not None:
                trial.report(best_val_acc, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        
        logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
        return best_val_acc
    
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        return 0.0


def objective(trial: optuna.Trial) -> float:
    """Optuna objective function"""
    hyperparams = {
        'dropout': trial.suggest_float('dropout', 0.0, 0.5),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'stochastic_depth': trial.suggest_float('stochastic_depth', 0.0, 0.5),
        'masking_ratio': trial.suggest_float('masking_ratio', 0.1, 0.9),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
        'layer_wise_lr_decay': trial.suggest_float('layer_wise_lr_decay', 0.7, 1.0),
        'gradient_clipping': trial.suggest_float('gradient_clipping', 0.0, 2.0),
        'label_smoothing': trial.suggest_float('label_smoothing', 0.0, 0.3),
    }
    
    config = TrainerConfig()
    val_accuracy = train_model(hyperparams, config, trial)
    return val_accuracy


def run_hyperparameter_optimization():
    """Run Optuna hyperparameter optimization"""
    logger.info("Starting hyperparameter optimization...")
    
    set_seed(42)
    config = TrainerConfig()
    
    # Create Optuna study
    sampler = TPESampler(seed=42)
    pruner = MedianPruner()
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        pruner=pruner
    )
    
    # Optimize
    n_trials = 10  # Adjust based on computational budget
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Get best trial
    best_trial = study.best_trial
    logger.info(f"\nBest trial: {best_trial.number}")
    logger.info(f"Best value: {best_trial.value:.4f}")
    logger.info("Best hyperparameters:")
    for key, value in best_trial.params.items():
        logger.info(f"  {key}: {value}")
    
    # Save best hyperparameters
    best_hyperparams = {
        'best_value': best_trial.value,
        'hyperparameters': best_trial.params,
        'timestamp': datetime.now().isoformat()
    }
    
    output_file = Path(__file__).parent / 'best_hyperparameters.json'
    with open(output_file, 'w') as f:
        json.dump(best_hyperparams, f, indent=4)
    
    logger.info(f"\nBest hyperparameters saved to {output_file}")
    
    # Save study details
    study_file = Path(__file__).parent / 'study_details.json'
    study_details = {
        'n_trials': len(study.trials),
        'best_value': best_trial.value,
        'best_params': best_trial.params,
        'trials': [
            {
                'number': trial.number,
                'value': trial.value,
                'params': trial.params,
                'state': trial.state.name
            }
            for trial in study.trials
        ]
    }
    with open(study_file, 'w') as f:
        json.dump(study_details, f, indent=4)
    
    logger.info(f"Study details saved to {study_file}")
    
    return best_trial.params


if __name__ == '__main__':
    best_params = run_hyperparameter_optimization()