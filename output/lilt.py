import sys
from pathlib import Path
import json
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import the model module
from data.code import lilt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {DEVICE}")


class HyperparameterTuner:
    """
    Hyperparameter tuning class for LiLT model using Optuna.
    """
    
    def __init__(self, 
                 num_trials=20,
                 num_train_samples=100,
                 num_val_samples=20,
                 max_seq_length=512):
        """
        Initialize the tuner.
        
        Args:
            num_trials: Number of Optuna trials to run
            num_train_samples: Number of training samples for evaluation
            num_val_samples: Number of validation samples for evaluation
            max_seq_length: Maximum sequence length
        """
        self.num_trials = num_trials
        self.num_train_samples = num_train_samples
        self.num_val_samples = num_val_samples
        self.max_seq_length = max_seq_length
        self.best_params = None
        self.best_score = float('-inf')
        self.trial_results = []
        
    def create_dummy_data(self, batch_size, seq_length, vocab_size=30522, num_labels=7):
        """
        Create dummy data for testing.
        
        Args:
            batch_size: Batch size
            seq_length: Sequence length
            vocab_size: Vocabulary size
            num_labels: Number of labels for token classification
            
        Returns:
            input_ids, bbox, attention_mask, token_type_ids, labels
        """
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
        bbox = torch.randint(0, 1000, (batch_size, seq_length, 4))
        attention_mask = torch.ones(batch_size, seq_length)
        token_type_ids = torch.zeros(batch_size, seq_length, dtype=torch.long)
        labels = torch.randint(0, num_labels, (batch_size, seq_length))
        
        return input_ids, bbox, attention_mask, token_type_ids, labels
    
    def create_config(self, hyperparams):
        """
        Create a configuration object with given hyperparameters.
        
        Args:
            hyperparams: Dictionary of hyperparameters
            
        Returns:
            LiLTRobertaLikeConfig object
        """
        from data.code.configuration_LiLTRobertaLike import LiLTRobertaLikeConfig
        
        config = LiLTRobertaLikeConfig(
            vocab_size=30522,
            hidden_size=hyperparams['hidden_size'],
            num_hidden_layers=hyperparams['num_hidden_layers'],
            num_attention_heads=hyperparams['num_attention_heads'],
            intermediate_size=hyperparams['hidden_size'] * 4,
            hidden_act='gelu',
            hidden_dropout_prob=hyperparams['dropout_rate'],
            attention_probs_dropout_prob=hyperparams['dropout_rate'],
            max_position_embeddings=hyperparams['max_seq_length'],
            type_vocab_size=2,
            initializer_range=0.02,
            layer_norm_eps=1e-12,
            pad_token_id=0,
            gradient_checkpointing=False,
            channel_shrink_ratio=4,
            num_labels=7,
        )
        return config
    
    def train_epoch(self, model, train_loader, optimizer, scheduler, criterion):
        """
        Train for one epoch.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            criterion: Loss function
            
        Returns:
            Average training loss
        """
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            try:
                input_ids, bbox, attention_mask, token_type_ids, labels = batch
                input_ids = input_ids.to(DEVICE)
                bbox = bbox.to(DEVICE)
                attention_mask = attention_mask.to(DEVICE)
                token_type_ids = token_type_ids.to(DEVICE)
                labels = labels.to(DEVICE)
                
                optimizer.zero_grad()
                
                outputs = model(
                    input_ids=input_ids,
                    bbox=bbox,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                logger.warning(f"Error in training batch: {str(e)}")
                continue
        
        return total_loss / max(num_batches, 1)
    
    def validate(self, model, val_loader):
        """
        Validate the model.
        
        Args:
            model: Model to validate
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                try:
                    input_ids, bbox, attention_mask, token_type_ids, labels = batch
                    input_ids = input_ids.to(DEVICE)
                    bbox = bbox.to(DEVICE)
                    attention_mask = attention_mask.to(DEVICE)
                    token_type_ids = token_type_ids.to(DEVICE)
                    labels = labels.to(DEVICE)
                    
                    outputs = model(
                        input_ids=input_ids,
                        bbox=bbox,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        labels=labels
                    )
                    
                    loss = outputs.loss
                    total_loss += loss.item()
                    num_batches += 1
                    
                except Exception as e:
                    logger.warning(f"Error in validation batch: {str(e)}")
                    continue
        
        return total_loss / max(num_batches, 1)
    
    def objective(self, trial: Trial) -> float:
        """
        Optuna objective function.
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Validation loss (lower is better)
        """
        try:
            # Suggest hyperparameters
            hyperparams = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
                'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32]),
                'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                'hidden_size': trial.suggest_categorical('hidden_size', [256, 384, 512]),
                'num_attention_heads': trial.suggest_categorical('num_attention_heads', [8, 12, 16]),
                'num_hidden_layers': trial.suggest_categorical('num_hidden_layers', [3, 6, 12]),
                'max_seq_length': trial.suggest_categorical('max_seq_length', [128, 256, 512]),
            }
            
            logger.info(f"\nTrial {trial.number}: {hyperparams}")
            
            # Validate hidden size is divisible by num_attention_heads
            if hyperparams['hidden_size'] % hyperparams['num_attention_heads'] != 0:
                return float('inf')
            
            # Create configuration
            config = self.create_config(hyperparams)
            
            # Create model
            model = lilt.LiLTRobertaLikeForTokenClassification(config)
            model = model.to(DEVICE)
            
            # Create optimizer
            optimizer = optim.AdamW(
                model.parameters(),
                lr=hyperparams['learning_rate'],
                weight_decay=hyperparams['weight_decay']
            )
            
            # Create learning rate scheduler
            num_training_steps = (self.num_train_samples // hyperparams['batch_size']) * 3
            scheduler = optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=0.1,
                total_iters=num_training_steps
            )
            
            # Create dummy data
            train_input_ids, train_bbox, train_attention_mask, train_token_type_ids, train_labels = \
                self.create_dummy_data(self.num_train_samples, hyperparams['max_seq_length'])
            
            val_input_ids, val_bbox, val_attention_mask, val_token_type_ids, val_labels = \
                self.create_dummy_data(self.num_val_samples, hyperparams['max_seq_length'])
            
            # Create data loaders
            train_dataset = TensorDataset(
                train_input_ids, train_bbox, train_attention_mask, train_token_type_ids, train_labels
            )
            train_loader = DataLoader(train_dataset, batch_size=hyperparams['batch_size'], shuffle=True)
            
            val_dataset = TensorDataset(
                val_input_ids, val_bbox, val_attention_mask, val_token_type_ids, val_labels
            )
            val_loader = DataLoader(val_dataset, batch_size=hyperparams['batch_size'])
            
            # Train for a few epochs
            num_epochs = 3
            best_val_loss = float('inf')
            
            for epoch in range(num_epochs):
                train_loss = self.train_epoch(model, train_loader, optimizer, scheduler, None)
                val_loss = self.validate(model, val_loader)
                
                logger.info(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                
                # Early stopping
                if best_val_loss > 100:
                    logger.warning("Validation loss too high, stopping trial")
                    return best_val_loss
            
            # Clean up
            del model, optimizer, scheduler
            torch.cuda.empty_cache()
            
            # Store results
            trial_result = {
                'trial_number': trial.number,
                'hyperparams': hyperparams,
                'validation_loss': float(best_val_loss)
            }
            self.trial_results.append(trial_result)
            
            if best_val_loss < self.best_score:
                self.best_score = best_val_loss
                self.best_params = hyperparams
            
            return best_val_loss
            
        except Exception as e:
            logger.error(f"Error in trial {trial.number}: {str(e)}")
            return float('inf')
    
    def run_study(self):
        """
        Run the Optuna study.
        """
        logger.info("Starting hyperparameter optimization...")
        
        sampler = TPESampler(seed=42)
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler
        )
        
        study.optimize(
            self.objective,
            n_trials=self.num_trials,
            show_progress_bar=True
        )
        
        # Log results
        logger.info("\n" + "="*80)
        logger.info("OPTIMIZATION RESULTS")
        logger.info("="*80)
        logger.info(f"Best Score (Validation Loss): {self.best_score:.6f}")
        logger.info(f"\nBest Hyperparameters:")
        for key, value in self.best_params.items():
            logger.info(f"  {key}: {value}")
        logger.info("="*80 + "\n")
        
        return study
    
    def save_best_params(self, output_path='best_hyperparameters.json'):
        """
        Save best hyperparameters to a JSON file.
        
        Args:
            output_path: Path to save the JSON file
        """
        if self.best_params is None:
            logger.warning("No best parameters to save")
            return
        
        output_data = {
            'timestamp': datetime.now().isoformat(),
            'best_validation_loss': float(self.best_score),
            'best_hyperparameters': self.best_params,
            'trial_results': self.trial_results
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Best hyperparameters saved to {output_path}")


def main():
    """
    Main function to run hyperparameter tuning.
    """
    logger.info("Initializing hyperparameter tuner...")
    
    tuner = HyperparameterTuner(
        num_trials=20,
        num_train_samples=100,
        num_val_samples=20,
        max_seq_length=256
    )
    
    study = tuner.run_study()
    tuner.save_best_params('best_hyperparameters.json')
    
    logger.info("Hyperparameter optimization completed!")
    
    return tuner.best_params


if __name__ == '__main__':
    best_params = main()