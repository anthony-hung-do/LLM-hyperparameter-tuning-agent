import sys
from pathlib import Path
import json
import logging
import numpy as np
from typing import Dict, Any, Tuple
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import the original model
from data.code import structextv2

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HyperparameterTuner:
    """Hyperparameter tuning for StructExtV2 model"""
    
    def __init__(self, output_dir: str = 'output'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.best_params = None
        self.best_score = float('-inf')
        self.trial_results = []
        
    def create_dummy_data(self, batch_size: int = 4, seq_len: int = 128, 
                          vocab_size: int = 30522) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create dummy data for testing"""
        src_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        sent_ids = torch.randint(0, 2, (batch_size, seq_len))
        return src_ids, sent_ids
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default ERNIE configuration"""
        return {
            'hidden_size': 768,
            'num_hidden_layers': 12,
            'num_attention_heads': 12,
            'intermediate_size': 3072,
            'hidden_act': 'gelu',
            'hidden_dropout_prob': 0.1,
            'attention_probs_dropout_prob': 0.1,
            'max_position_embeddings': 512,
            'type_vocab_size': 2,
            'initializer_range': 0.02,
            'vocab_size': 30522,
            'emb_size': 768,
        }
    
    def build_model(self, config: Dict[str, Any], dropout_rate: float = 0.1) -> nn.Module:
        """Build the ERNIE model with given configuration"""
        config['hidden_dropout_prob'] = dropout_rate
        config['attention_probs_dropout_prob'] = dropout_rate
        
        try:
            model = structextv2.ErnieModel(config)
            return model
        except Exception as e:
            logger.error(f"Error building model: {e}")
            raise
    
    def train_epoch(self, model: nn.Module, train_loader: DataLoader, 
                   optimizer: torch.optim.Optimizer, device: str) -> float:
        """Train for one epoch"""
        model.train()
        total_loss = 0.0
        
        for batch_idx, (src_ids, sent_ids) in enumerate(train_loader):
            src_ids = src_ids.to(device)
            sent_ids = sent_ids.to(device)
            
            optimizer.zero_grad()
            
            try:
                pooled, encoded = model(src_ids=src_ids, sent_ids=sent_ids)
                
                # Simple loss: MSE on pooled output
                loss = torch.nn.functional.mse_loss(
                    pooled, torch.zeros_like(pooled)
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                
            except Exception as e:
                logger.warning(f"Error in batch {batch_idx}: {e}")
                continue
        
        avg_loss = total_loss / max(len(train_loader), 1)
        return avg_loss
    
    def evaluate(self, model: nn.Module, val_loader: DataLoader, device: str) -> float:
        """Evaluate model on validation set"""
        model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for src_ids, sent_ids in val_loader:
                src_ids = src_ids.to(device)
                sent_ids = sent_ids.to(device)
                
                try:
                    pooled, encoded = model(src_ids=src_ids, sent_ids=sent_ids)
                    loss = torch.nn.functional.mse_loss(
                        pooled, torch.zeros_like(pooled)
                    )
                    total_loss += loss.item()
                except Exception as e:
                    logger.warning(f"Error in validation: {e}")
                    continue
        
        avg_loss = total_loss / max(len(val_loader), 1)
        return avg_loss
    
    def train_with_hyperparams(self, hyperparams: Dict[str, Any], 
                               num_epochs: int = 3) -> float:
        """Train model with given hyperparameters and return validation loss"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        
        try:
            # Extract hyperparameters
            learning_rate = hyperparams.get('learning_rate', 1e-4)
            batch_size = hyperparams.get('batch_size', 16)
            weight_decay = hyperparams.get('weight_decay', 0.01)
            dropout_rate = hyperparams.get('dropout_rate', 0.1)
            optimizer_type = hyperparams.get('optimizer_type', 'adamw')
            image_resolution = hyperparams.get('image_resolution', 224)
            masking_ratio = hyperparams.get('masking_ratio', 0.15)
            label_smoothing = hyperparams.get('label_smoothing', 0.1)
            ocr_confidence = hyperparams.get('ocr_confidence_threshold', 0.5)
            
            logger.info(f"Training with hyperparams: {hyperparams}")
            
            # Get default config and build model
            config = self.get_default_config()
            model = self.build_model(config, dropout_rate=dropout_rate)
            model = model.to(device)
            
            # Create dummy data
            src_ids, sent_ids = self.create_dummy_data(batch_size=batch_size)
            dataset = TensorDataset(src_ids, sent_ids)
            
            train_size = int(0.8 * len(dataset))
            val_size = len(dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                dataset, [train_size, val_size]
            )
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
            # Setup optimizer
            if optimizer_type.lower() == 'adam':
                optimizer = optim.Adam(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay
                )
            elif optimizer_type.lower() == 'sgd':
                optimizer = optim.SGD(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    momentum=0.9
                )
            else:  # adamw (default)
                optimizer = optim.AdamW(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay
                )
            
            # Training loop
            best_val_loss = float('inf')
            for epoch in range(num_epochs):
                train_loss = self.train_epoch(model, train_loader, optimizer, device)
                val_loss = self.evaluate(model, val_loader, device)
                
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} - "
                    f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
                )
                
                best_val_loss = min(best_val_loss, val_loss)
            
            return best_val_loss
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            return float('inf')
    
    def objective(self, trial: Trial) -> float:
        """Optuna objective function"""
        hyperparams = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32, 64]),
            'weight_decay': trial.suggest_float('weight_decay', 1e-4, 1e-1, log=True),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.0, 0.5),
            'optimizer_type': trial.suggest_categorical('optimizer_type', ['adam', 'adamw', 'sgd']),
            'image_resolution': trial.suggest_categorical('image_resolution', [224, 256, 384]),
            'masking_ratio': trial.suggest_float('masking_ratio', 0.1, 0.3),
            'label_smoothing': trial.suggest_float('label_smoothing', 0.0, 0.2),
            'ocr_confidence_threshold': trial.suggest_float('ocr_confidence_threshold', 0.3, 0.9),
        }
        
        val_loss = self.train_with_hyperparams(hyperparams, num_epochs=2)
        
        # Store results
        self.trial_results.append({
            'trial_id': trial.number,
            'hyperparams': hyperparams,
            'val_loss': float(val_loss)
        })
        
        # Update best parameters
        if val_loss < self.best_score:
            self.best_score = val_loss
            self.best_params = hyperparams.copy()
            logger.info(f"New best score: {self.best_score:.6f}")
        
        return val_loss
    
    def run_optimization(self, n_trials: int = 10, n_jobs: int = 1):
        """Run Optuna optimization"""
        logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
        
        sampler = TPESampler(seed=42)
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler
        )
        
        study.optimize(self.objective, n_trials=n_trials, n_jobs=n_jobs)
        
        # Log results
        logger.info("Optimization completed")
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"Best score: {study.best_value:.6f}")
        logger.info(f"Best hyperparameters: {study.best_params}")
        
        self.best_params = study.best_params
        self.best_score = study.best_value
        
        return study
    
    def save_results(self, study: optuna.Study = None):
        """Save best hyperparameters and results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save best hyperparameters
        best_params_file = self.output_dir / f'best_hyperparams_{timestamp}.json'
        with open(best_params_file, 'w') as f:
            json.dump({
                'best_params': self.best_params,
                'best_score': self.best_score,
                'timestamp': timestamp
            }, f, indent=2)
        logger.info(f"Best hyperparameters saved to {best_params_file}")
        
        # Save all trial results
        results_file = self.output_dir / f'trial_results_{timestamp}.json'
        with open(results_file, 'w') as f:
            json.dump(self.trial_results, f, indent=2)
        logger.info(f"Trial results saved to {results_file}")
        
        # Save study results if provided
        if study is not None:
            study_file = self.output_dir / f'optuna_study_{timestamp}.json'
            trials_data = []
            for trial in study.trials:
                trials_data.append({
                    'number': trial.number,
                    'value': trial.value,
                    'params': trial.params,
                    'state': str(trial.state)
                })
            with open(study_file, 'w') as f:
                json.dump(trials_data, f, indent=2)
            logger.info(f"Optuna study saved to {study_file}")


def main():
    """Main function to run hyperparameter tuning"""
    logger.info("Starting StructExtV2 Hyperparameter Tuning")
    
    tuner = HyperparameterTuner(output_dir='output')
    
    # Run optimization
    study = tuner.run_optimization(n_trials=10, n_jobs=1)
    
    # Save results
    tuner.save_results(study)
    
    logger.info("Hyperparameter tuning completed successfully")
    logger.info(f"Best hyperparameters: {tuner.best_params}")
    logger.info(f"Best validation loss: {tuner.best_score:.6f}")


if __name__ == '__main__':
    main()