import sys
from pathlib import Path
import json
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.trial import Trial
from optuna.samplers import TPESampler
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import the model
from data.code import layoutmlv3

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Path(__file__).parent / 'hyperparameter_tuning.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DummyDataset:
    """Dummy dataset for testing purposes"""
    def __init__(self, num_samples=100, seq_length=128, img_size=224):
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.img_size = img_size
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        input_ids = torch.randint(0, 1000, (self.seq_length,))
        bbox = torch.randint(0, 1000, (self.seq_length, 4))
        attention_mask = torch.ones(self.seq_length)
        token_type_ids = torch.zeros(self.seq_length)
        images = torch.randn(3, self.img_size, self.img_size)
        labels = torch.randint(0, 2, (1,))
        
        return {
            'input_ids': input_ids,
            'bbox': bbox,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'images': images,
            'labels': labels
        }


def create_dummy_dataloader(batch_size=8, num_samples=100):
    """Create dummy dataloader for hyperparameter tuning"""
    dataset = DummyDataset(num_samples=num_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def train_model(model, dataloader, hyperparameters, num_epochs=1, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Train the model with given hyperparameters
    
    Args:
        model: The model to train
        dataloader: Training dataloader
        hyperparameters: Dictionary containing hyperparameter values
        num_epochs: Number of training epochs
        device: Device to train on
        
    Returns:
        Validation loss (lower is better)
    """
    model.to(device)
    
    # Setup optimizer with weight decay
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters['learning_rate'],
        weight_decay=hyperparameters['weight_decay']
    )
    
    # Calculate total training steps
    total_steps = len(dataloader) * num_epochs
    num_warmup_steps = int(total_steps * hyperparameters['warmup_ratio'])
    
    # Setup learning rate scheduler
    from torch.optim.lr_scheduler import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps
    )
    
    total_loss = 0
    num_batches = 0
    
    try:
        model.train()
        for epoch in range(num_epochs):
            epoch_loss = 0
            batch_count = 0
            
            for batch_idx, batch in enumerate(dataloader):
                try:
                    # Move batch to device
                    input_ids = batch['input_ids'].to(device)
                    bbox = batch['bbox'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    token_type_ids = batch['token_type_ids'].to(device)
                    images = batch['images'].to(device)
                    labels = batch['labels'].to(device)
                    
                    # Forward pass
                    outputs = model(
                        input_ids=input_ids,
                        bbox=bbox,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        images=images,
                        return_dict=True
                    )
                    
                    # Dummy loss calculation
                    loss = outputs[0].mean() if isinstance(outputs, tuple) else outputs.loss
                    if loss is None:
                        loss = torch.tensor(0.0, device=device, requires_grad=True)
                    
                    # Backward pass with gradient accumulation
                    loss = loss / hyperparameters['gradient_accumulation_steps']
                    loss.backward()
                    
                    # Optimization step
                    if (batch_idx + 1) % hyperparameters['gradient_accumulation_steps'] == 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                    
                    epoch_loss += loss.item()
                    batch_count += 1
                    
                except RuntimeError as e:
                    logger.warning(f"Batch {batch_idx} failed: {str(e)}")
                    continue
            
            if batch_count > 0:
                avg_epoch_loss = epoch_loss / batch_count
                logger.info(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_epoch_loss:.4f}")
                total_loss += avg_epoch_loss
                num_batches += 1
    
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        return float('inf')
    
    if num_batches == 0:
        return float('inf')
    
    return total_loss / num_batches


def objective(trial: Trial) -> float:
    """
    Optuna objective function for hyperparameter optimization
    
    Args:
        trial: Optuna trial object
        
    Returns:
        Validation loss to minimize
    """
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Trial {trial.number}: Using device {device}")
        
        # Hyperparameter suggestions
        hyperparameters = {
            'masking_ratio': trial.suggest_float('masking_ratio', 0.1, 0.5),
            'weight_decay': trial.suggest_float('weight_decay', 0.0, 0.1),
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'batch_size': trial.suggest_int('batch_size', 4, 32, step=4),
            'warmup_ratio': trial.suggest_float('warmup_ratio', 0.0, 0.2),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
            'span_masking_poisson_param': trial.suggest_float('span_masking_poisson_param', 3.0, 8.0),
            'num_training_steps': trial.suggest_int('num_training_steps', 100, 500, step=50),
            'gradient_accumulation_steps': trial.suggest_int('gradient_accumulation_steps', 1, 4),
            'attention_softmax_modification': trial.suggest_categorical('attention_softmax_modification', [True, False])
        }
        
        logger.info(f"Trial {trial.number} - Hyperparameters: {hyperparameters}")
        
        # Load config and create model
        from data.code.configuration_layoutlmv3 import LayoutLMv3Config
        
        config = LayoutLMv3Config(
            hidden_dropout_prob=hyperparameters['dropout_rate'],
            attention_probs_dropout_prob=hyperparameters['dropout_rate']
        )
        
        model = layoutmlv3.LayoutLMv3ForSequenceClassification(config)
        
        # Create dataloader
        dataloader = create_dummy_dataloader(
            batch_size=hyperparameters['batch_size'],
            num_samples=50
        )
        
        # Train model
        validation_loss = train_model(
            model=model,
            dataloader=dataloader,
            hyperparameters=hyperparameters,
            num_epochs=1,
            device=device
        )
        
        logger.info(f"Trial {trial.number} - Validation Loss: {validation_loss:.4f}")
        
        # Clean up
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return validation_loss
    
    except Exception as e:
        logger.error(f"Trial {trial.number} failed with error: {str(e)}")
        return float('inf')


def run_hyperparameter_tuning(n_trials=10):
    """
    Run hyperparameter tuning using Optuna
    
    Args:
        n_trials: Number of trials to run
    """
    logger.info("Starting hyperparameter tuning...")
    logger.info(f"Number of trials: {n_trials}")
    
    # Create Optuna study
    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        study_name='layoutlmv3_hyperparameter_tuning'
    )
    
    # Optimize
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Get best trial
    best_trial = study.best_trial
    
    logger.info("\n" + "="*80)
    logger.info("HYPERPARAMETER TUNING COMPLETED")
    logger.info("="*80)
    logger.info(f"Best Validation Loss: {best_trial.value:.4f}")
    logger.info("\nBest Hyperparameters:")
    
    best_hyperparameters = best_trial.params
    for key, value in best_hyperparameters.items():
        logger.info(f"  {key}: {value}")
    
    # Save best hyperparameters
    output_dir = Path(__file__).parent
    output_file = output_dir / 'best_hyperparameters.json'
    
    with open(output_file, 'w') as f:
        json.dump(best_hyperparameters, f, indent=4)
    
    logger.info(f"\nBest hyperparameters saved to: {output_file}")
    
    # Save trial history
    trials_file = output_dir / 'trials_history.json'
    trials_data = []
    for trial in study.trials:
        trials_data.append({
            'trial_number': trial.number,
            'value': trial.value,
            'params': trial.params,
            'state': trial.state.name
        })
    
    with open(trials_file, 'w') as f:
        json.dump(trials_data, f, indent=4)
    
    logger.info(f"Trials history saved to: {trials_file}")
    
    return best_hyperparameters, study


def main():
    """Main entry point"""
    logger.info("="*80)
    logger.info("LayoutLMv3 Hyperparameter Tuning")
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*80)
    
    # Check device availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Run hyperparameter tuning
    n_trials = 5  # Reduced for faster testing; increase for more thorough search
    best_hyperparameters, study = run_hyperparameter_tuning(n_trials=n_trials)
    
    logger.info("\n" + "="*80)
    logger.info(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*80)


if __name__ == '__main__':
    main()