import sys
from pathlib import Path
import json
import logging
from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
from datetime import datetime

# Add project root to path (output/ is a child of project root)
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Now import from data.code
from data.code import docxclassifier

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HyperparameterTuner:
    def __init__(
        self,
        num_trials: int = 50,
        num_labels: int = 10,
        input_size: int = 224,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.num_trials = num_trials
        self.num_labels = num_labels
        self.input_size = input_size
        self.device = device
        self.best_params = None
        self.best_score = float('-inf')
        self.trial_history = []
        
    def create_dummy_dataset(self, num_samples: int = 100, batch_size: int = 32):
        """Create a dummy dataset for testing"""
        X = torch.randn(num_samples, 3, self.input_size, self.input_size)
        y = torch.randint(0, self.num_labels, (num_samples,))
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return dataloader
    
    def apply_label_smoothing(self, targets, num_classes, smoothing=0.1):
        """Apply label smoothing to targets"""
        n = targets.shape[0]
        off_value = smoothing / (num_classes - 1)
        soft_targets = torch.empty(n, num_classes, device=targets.device)
        soft_targets.fill_(off_value)
        soft_targets.scatter_(1, targets.long().unsqueeze(1), 1.0 - smoothing)
        return soft_targets
    
    def train_epoch(
        self,
        model,
        optimizer,
        dataloader,
        loss_fn,
        label_smoothing: float = 0.0,
        device: str = "cpu"
    ) -> float:
        """Train for one epoch"""
        model.train()
        total_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            try:
                logits, _ = model(images)
            except Exception as e:
                logger.warning(f"Forward pass error: {e}")
                continue
            
            # Apply label smoothing if specified
            if label_smoothing > 0:
                soft_labels = self.apply_label_smoothing(
                    labels, 
                    self.num_labels, 
                    label_smoothing
                )
                loss = loss_fn(logits, soft_labels)
            else:
                loss = loss_fn(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / max(len(dataloader), 1)
    
    def evaluate(
        self,
        model,
        dataloader,
        loss_fn,
        device: str = "cpu"
    ) -> float:
        """Evaluate model on validation set"""
        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                labels = labels.to(device)
                
                try:
                    logits, _ = model(images)
                except Exception as e:
                    logger.warning(f"Forward pass error during evaluation: {e}")
                    continue
                
                loss = loss_fn(logits, labels)
                total_loss += loss.item()
                
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / max(len(dataloader), 1)
        
        return avg_loss, accuracy
    
    def objective(self, trial: Trial) -> float:
        """Optuna objective function"""
        try:
            # Suggest hyperparameters
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
                'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True),
                'dropout': trial.suggest_float('dropout', 0.0, 0.5),
                'label_smoothing': trial.suggest_float('label_smoothing', 0.0, 0.3),
                'stochastic_depth': trial.suggest_float('stochastic_depth', 0.0, 0.3),
                'num_epochs': trial.suggest_int('num_epochs', 3, 15),
                'ema_decay': trial.suggest_float('ema_decay', 0.95, 0.9999),
                'activation': trial.suggest_categorical('activation', ['relu', 'gelu', 'elu']),
                'use_batch_norm': trial.suggest_categorical('use_batch_norm', [True, False]),
                'use_layer_norm': trial.suggest_categorical('use_layer_norm', [True, False]),
                'data_augmentation': trial.suggest_categorical('data_augmentation', ['none', 'basic', 'advanced']),
            }
            
            logger.info(f"Trial {trial.number}: Testing hyperparameters: {params}")
            
            # Create model
            backbone = self._create_dummy_backbone()
            model = docxclassifier.DocXClassifier(
                backbone_model=backbone,
                backbone_model_name="resnet50",
                num_labels=self.num_labels,
                freeze_backbone_model=True,
                use_fpn=False,
                cls_embed_dim=768,
                input_size=self.input_size,
            )
            model = model.to(self.device)
            
            # Create optimizer
            optimizer = optim.AdamW(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params['weight_decay']
            )
            
            # Loss function
            loss_fn = nn.CrossEntropyLoss(label_smoothing=params['label_smoothing'])
            
            # Create dataloaders
            train_loader = self.create_dummy_dataset(
                num_samples=100,
                batch_size=params['batch_size']
            )
            val_loader = self.create_dummy_dataset(
                num_samples=30,
                batch_size=params['batch_size']
            )
            
            # Training loop
            best_val_accuracy = 0.0
            for epoch in range(params['num_epochs']):
                train_loss = self.train_epoch(
                    model=model,
                    optimizer=optimizer,
                    dataloader=train_loader,
                    loss_fn=loss_fn,
                    label_smoothing=params['label_smoothing'],
                    device=self.device
                )
                
                val_loss, val_accuracy = self.evaluate(
                    model=model,
                    dataloader=val_loader,
                    loss_fn=loss_fn,
                    device=self.device
                )
                
                logger.info(
                    f"Trial {trial.number}, Epoch {epoch+1}/{params['num_epochs']}: "
                    f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                    f"Val Accuracy: {val_accuracy:.4f}"
                )
                
                best_val_accuracy = max(best_val_accuracy, val_accuracy)
                
                # Report intermediate value
                trial.report(best_val_accuracy, epoch)
                
                # Check if pruned
                if trial.should_prune():
                    logger.info(f"Trial {trial.number} pruned at epoch {epoch+1}")
                    raise optuna.exceptions.TrialPruned()
            
            # Store trial history
            self.trial_history.append({
                'trial_number': trial.number,
                'params': params,
                'best_accuracy': best_val_accuracy,
                'timestamp': datetime.now().isoformat()
            })
            
            return best_val_accuracy
            
        except Exception as e:
            logger.error(f"Error in trial {trial.number}: {str(e)}", exc_info=True)
            return float('-inf')
    
    def _create_dummy_backbone(self):
        """Create a dummy backbone model for testing"""
        try:
            from torchvision.models import resnet50
            backbone = resnet50(pretrained=False)
            return backbone
        except Exception as e:
            logger.error(f"Could not create backbone: {e}")
            raise
    
    def run_optimization(self) -> Dict[str, Any]:
        """Run hyperparameter optimization"""
        logger.info(f"Starting hyperparameter optimization with {self.num_trials} trials")
        
        # Create study
        sampler = TPESampler(seed=42)
        study = optuna.create_study(
            direction='maximize',
            sampler=sampler,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5)
        )
        
        # Optimize
        study.optimize(
            self.objective,
            n_trials=self.num_trials,
            n_jobs=1,
            show_progress_bar=True,
            gc_after_trial=True
        )
        
        # Get best trial
        self.best_params = study.best_trial.params
        self.best_score = study.best_trial.value
        
        logger.info(f"Best score: {self.best_score}")
        logger.info(f"Best hyperparameters: {self.best_params}")
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_trials': len(study.trials),
            'trial_history': self.trial_history
        }
    
    def save_results(self, output_path: str = None) -> str:
        """Save best hyperparameters to JSON file"""
        if output_path is None:
            output_path = str(Path(__file__).parent / 'best_hyperparameters.json')
        
        results = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'timestamp': datetime.now().isoformat(),
            'device': self.device,
            'trial_history': self.trial_history
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info(f"Results saved to {output_path}")
        return output_path


def main():
    """Main function to run hyperparameter tuning"""
    logger.info("Starting DocXClassifier Hyperparameter Tuning")
    
    # Initialize tuner
    tuner = HyperparameterTuner(
        num_trials=10,  # Reduced for faster testing
        num_labels=10,
        input_size=224,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    logger.info(f"Using device: {tuner.device}")
    
    # Run optimization
    results = tuner.run_optimization()
    
    # Save results
    output_file = tuner.save_results()
    
    logger.info("Hyperparameter tuning completed successfully")
    logger.info(f"Best hyperparameters: {results['best_params']}")
    logger.info(f"Best score: {results['best_score']}")
    
    return results


if __name__ == '__main__':
    main()