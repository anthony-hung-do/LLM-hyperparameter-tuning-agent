import sys
from pathlib import Path
import json
import logging
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ExponentialLR
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import optuna
from optuna.trial import Trial
from optuna.study import Study
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from data.code
from data.code import tilt

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """Manages hyperparameter tuning for T5 models"""
    
    def __init__(self, 
                 model_class=tilt.T5ForConditionalGeneration,
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 n_trials=20):
        self.model_class = model_class
        self.device = device
        self.n_trials = n_trials
        self.best_params = None
        self.best_score = float('-inf')
        self.trial_results = []
        
        logger.info(f"Using device: {self.device}")
    
    def create_dummy_data(self, 
                         batch_size: int = 4, 
                         seq_length: int = 128,
                         vocab_size: int = 32128,
                         num_batches: int = 5) -> DataLoader:
        """Create dummy data for training"""
        input_ids = torch.randint(0, vocab_size, (num_batches * batch_size, seq_length))
        attention_mask = torch.ones((num_batches * batch_size, seq_length))
        labels = torch.randint(0, vocab_size, (num_batches * batch_size, seq_length))
        
        dataset = TensorDataset(input_ids, attention_mask, labels)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        return dataloader
    
    def get_optimizer(self, model: nn.Module, optimizer_type: str, learning_rate: float) -> optim.Optimizer:
        """Get optimizer based on type"""
        optimizer_map = {
            'adam': optim.Adam,
            'adamw': optim.AdamW,
            'sgd': optim.SGD,
            'rmsprop': optim.RMSprop,
        }
        
        optimizer_class = optimizer_map.get(optimizer_type.lower(), optim.AdamW)
        return optimizer_class(model.parameters(), lr=learning_rate)
    
    def get_scheduler(self, optimizer: optim.Optimizer, 
                     scheduler_type: str, 
                     num_steps: int):
        """Get learning rate scheduler"""
        if scheduler_type.lower() == 'step':
            return StepLR(optimizer, step_size=max(1, num_steps // 4), gamma=0.1)
        elif scheduler_type.lower() == 'cosine':
            return CosineAnnealingLR(optimizer, T_max=num_steps)
        elif scheduler_type.lower() == 'exponential':
            return ExponentialLR(optimizer, gamma=0.95)
        else:
            return StepLR(optimizer, step_size=max(1, num_steps // 4), gamma=0.1)
    
    def train_epoch(self,
                   model: nn.Module,
                   dataloader: DataLoader,
                   optimizer: optim.Optimizer,
                   scheduler,
                   num_steps: int,
                   masking_probability: float = 0.15) -> float:
        """Train for one epoch"""
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for step, (input_ids, attention_mask, labels) in enumerate(dataloader):
            if step >= num_steps:
                break
            
            # Apply masking to labels for language modeling
            masked_labels = labels.clone()
            mask_indices = torch.rand(labels.shape) < masking_probability
            masked_labels[mask_indices] = -100
            
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            masked_labels = masked_labels.to(self.device)
            
            optimizer.zero_grad()
            
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=masked_labels,
                    decoder_input_ids=input_ids
                )
                
                loss = outputs.loss
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                if scheduler is not None:
                    scheduler.step()
                
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                logger.warning(f"Error during training step {step}: {str(e)}")
                continue
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def train_model(self, hyperparams: Dict[str, Any]) -> float:
        """Train model with given hyperparameters and return validation metric"""
        try:
            batch_size = hyperparams['batch_size']
            learning_rate = hyperparams['learning_rate']
            num_steps = hyperparams['num_steps']
            num_epochs = hyperparams['num_epochs']
            scheduler_type = hyperparams['scheduler_type']
            optimizer_type = hyperparams['optimizer_type']
            decoder_depth = hyperparams['decoder_depth']
            initial_lr = hyperparams['initial_lr']
            masking_prob = hyperparams['masking_probability']
            
            logger.info(f"Training with hyperparams: {hyperparams}")
            
            # Create a minimal config
            from transformers import T5Config
            config = T5Config(
                vocab_size=32128,
                d_model=256,
                d_kv=64,
                d_ff=1024,
                num_layers=int(decoder_depth),
                num_decoder_layers=int(decoder_depth),
                num_heads=4,
                relative_attention_num_buckets=32,
                dropout_rate=0.1,
                layer_norm_epsilon=1e-6,
                initializer_factor=1.0,
                feed_forward_proj="relu",
                is_encoder_decoder=True,
                is_decoder=False,
                load_weights=False,
                _name_or_path="t5-base",
                num_classes=32128
            )
            
            model = self.model_class(config).to(self.device)
            
            # Create dummy data
            dataloader = self.create_dummy_data(
                batch_size=batch_size,
                num_batches=max(2, num_steps // batch_size)
            )
            
            # Setup optimizer and scheduler
            optimizer = self.get_optimizer(model, optimizer_type, initial_lr)
            scheduler = self.get_scheduler(optimizer, scheduler_type, num_steps * num_epochs)
            
            # Training loop
            best_loss = float('inf')
            for epoch in range(num_epochs):
                avg_loss = self.train_epoch(
                    model=model,
                    dataloader=dataloader,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    num_steps=num_steps,
                    masking_probability=masking_prob
                )
                
                logger.info(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")
                
                if avg_loss < best_loss:
                    best_loss = avg_loss
            
            # Return negative loss as we want to minimize it (Optuna maximizes by default)
            score = -best_loss
            logger.info(f"Trial score: {score:.4f}")
            
            return score
            
        except Exception as e:
            logger.error(f"Error during model training: {str(e)}")
            return float('-inf')
    
    def objective(self, trial: Trial) -> float:
        """Optuna objective function"""
        
        # Define hyperparameter search space
        hyperparams = {
            'batch_size': trial.suggest_categorical('batch_size', [4, 8, 16, 32]),
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'num_steps': trial.suggest_int('num_steps', 10, 50, step=10),
            'num_epochs': trial.suggest_int('num_epochs', 1, 3),
            'scheduler_type': trial.suggest_categorical('scheduler_type', ['step', 'cosine', 'exponential']),
            'optimizer_type': trial.suggest_categorical('optimizer_type', ['adam', 'adamw', 'sgd']),
            'decoder_depth': trial.suggest_int('decoder_depth', 2, 6),
            'initial_lr': trial.suggest_float('initial_lr', 1e-5, 1e-3, log=True),
            'masking_probability': trial.suggest_float('masking_probability', 0.1, 0.3),
        }
        
        score = self.train_model(hyperparams)
        
        # Store results
        trial_result = {
            'trial_number': trial.number,
            'hyperparams': hyperparams,
            'score': score
        }
        self.trial_results.append(trial_result)
        
        # Update best parameters
        if score > self.best_score:
            self.best_score = score
            self.best_params = hyperparams
            logger.info(f"New best score: {self.best_score:.4f}")
        
        return score
    
    def optimize(self, n_trials: int = None, direction: str = 'maximize') -> Dict[str, Any]:
        """Run Optuna optimization"""
        n_trials = n_trials or self.n_trials
        
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
        
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(
            direction=direction,
            sampler=sampler
        )
        
        study.optimize(self.objective, n_trials=n_trials, show_progress_bar=True)
        
        logger.info(f"Optimization complete!")
        logger.info(f"Best score: {study.best_value:.4f}")
        logger.info(f"Best params: {study.best_params}")
        
        return study
    
    def save_results(self, output_dir: str = './output') -> None:
        """Save best hyperparameters and trial results"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save best hyperparameters
        best_params_path = output_path / 'best_hyperparameters.json'
        with open(best_params_path, 'w') as f:
            json.dump(self.best_params, f, indent=4)
        logger.info(f"Best hyperparameters saved to {best_params_path}")
        
        # Save all trial results
        results_path = output_path / 'trial_results.json'
        with open(results_path, 'w') as f:
            json.dump(self.trial_results, f, indent=4)
        logger.info(f"Trial results saved to {results_path}")
        
        # Save summary
        summary = {
            'best_score': self.best_score,
            'best_params': self.best_params,
            'total_trials': len(self.trial_results),
            'optimization_complete': True
        }
        summary_path = output_path / 'optimization_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        logger.info(f"Summary saved to {summary_path}")


def main():
    """Main function to run hyperparameter tuning"""
    logger.info("=" * 80)
    logger.info("Starting Hyperparameter Tuning for T5ForConditionalGeneration")
    logger.info("=" * 80)
    
    # Initialize tuner
    tuner = HyperparameterTuner(
        model_class=tilt.T5ForConditionalGeneration,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        n_trials=10  # Reduced for faster testing
    )
    
    # Run optimization
    study = tuner.optimize(n_trials=10)
    
    # Save results
    tuner.save_results('./output')
    
    logger.info("=" * 80)
    logger.info("Hyperparameter Tuning Complete")
    logger.info("=" * 80)
    
    return study, tuner


if __name__ == '__main__':
    study, tuner = main()