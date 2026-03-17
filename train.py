#!/usr/bin/env python3
"""
Main training script for DeepSeek Code Completion Assistant.

This script wires together data collection, FIM transformation, tokenization, 
and training to create a complete training pipeline.

Usage:
    python train.py --config training_config.json --output ./adapters
    python train.py --languages python typescript --epochs 3 --batch-size 4
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer
from datasets import Dataset

# Import our modules
from data_module.data_collection import collect_data
from data_module.fim_transform import apply_fim_transform
from data_module.tokenization import tokenize_dataset, create_dataloaders
from training_module.training import (
    load_quantized_model, 
    setup_lora_adapter, 
    train_model,
    TrainingMetrics,
    get_memory_usage
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train DeepSeek Code Completion Assistant",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration file
    parser.add_argument(
        "--config", 
        type=str,
        help="Path to training configuration JSON file"
    )
    
    # Data arguments
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["python", "typescript", "javascript"],
        help="Programming languages to include in training data"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10000,
        help="Number of code samples to collect for training"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum sequence length in tokens"
    )
    
    # Training arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default="deepseek-ai/deepseek-coder-1.3b-base",
        help="Base model name from HuggingFace"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Number of warmup steps"
    )
    
    # LoRA arguments
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="LoRA rank"
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA alpha"
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout"
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for trained adapter"
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps"
    )
    
    # System arguments
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    parser.add_argument(
        "--memory-limit",
        type=float,
        default=7.0,
        help="Memory limit in GB"
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in configuration file: {e}")
        sys.exit(1)


def merge_config(args: argparse.Namespace, config: Optional[Dict] = None) -> Dict:
    """Merge command line arguments with configuration file."""
    # Start with command line arguments
    merged = vars(args).copy()
    
    # Override with config file if provided
    if config:
        for key, value in config.items():
            if key in merged:
                merged[key] = value
            else:
                logger.warning(f"Unknown config key: {key}")
    
    return merged


def validate_config(config: Dict) -> None:
    """Validate training configuration."""
    # Check memory limit
    current_memory = get_memory_usage()
    if current_memory > config['memory_limit']:
        logger.error(f"Current memory usage ({current_memory:.1f}GB) exceeds limit ({config['memory_limit']}GB)")
        sys.exit(1)
    
    # Check output directory
    output_dir = Path(config['output'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check batch size
    effective_batch_size = config['batch_size'] * config['gradient_accumulation_steps']
    if effective_batch_size < 4:
        logger.warning(f"Effective batch size ({effective_batch_size}) is very small, may affect training quality")
    
    # Check learning rate
    if config['learning_rate'] > 1e-3:
        logger.warning(f"Learning rate ({config['learning_rate']}) is high, may cause instability")
    
    logger.info("Configuration validation passed")


def prepare_training_data(config: Dict) -> Dataset:
    """Prepare training data with FIM transformation."""
    logger.info("Starting data preparation...")
    
    # Step 1: Collect raw data
    logger.info(f"Collecting {config['num_samples']} samples for languages: {config['languages']}")
    raw_dataset = collect_data(
        languages=config['languages'],
        num_samples=config['num_samples']
    )
    
    logger.info(f"Collected {len(raw_dataset)} code samples")
    
    # Step 2: Apply FIM transformation
    logger.info("Applying FIM transformation...")
    fim_examples = []
    
    for i, example in enumerate(raw_dataset):
        try:
            # Apply FIM transform
            fim_example = apply_fim_transform(
                code=example['content'],
                language=example.get('language', 'unknown')
            )
            
            # Validate the example
            if fim_example.validate():
                fim_examples.append({
                    'prefix': fim_example.prefix,
                    'middle': fim_example.middle,
                    'suffix': fim_example.suffix,
                    'language': fim_example.language,
                    'prompt': fim_example.to_prompt()
                })
            
            if (i + 1) % 1000 == 0:
                logger.info(f"Processed {i + 1}/{len(raw_dataset)} examples")
                
        except Exception as e:
            logger.warning(f"Failed to process example {i}: {e}")
            continue
    
    logger.info(f"Created {len(fim_examples)} valid FIM examples")
    
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_list(fim_examples)
    
    return dataset


def main():
    """Main training pipeline."""
    logger.info("Starting DeepSeek Code Completion Assistant training")
    
    # Parse arguments
    args = parse_arguments()
    
    # Load configuration file if provided
    config_data = None
    if args.config:
        config_data = load_config(args.config)
    
    # Merge configuration
    config = merge_config(args, config_data)
    
    # Validate configuration
    validate_config(config)
    
    # Log configuration
    logger.info("Training configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    try:
        # Step 1: Prepare training data
        dataset = prepare_training_data(config)
        
        # Step 2: Load tokenizer
        logger.info(f"Loading tokenizer: {config['model_name']}")
        tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
        
        # Add special tokens if not present
        special_tokens = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"]
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        
        # Step 3: Tokenize dataset
        logger.info("Tokenizing dataset...")
        tokenized_dataset = tokenize_dataset(
            dataset=dataset,
            tokenizer=tokenizer,
            max_length=config['max_length']
        )
        
        # Step 4: Create dataloaders
        logger.info("Creating dataloaders...")
        train_dataloader = create_dataloaders(
            dataset=tokenized_dataset,
            batch_size=config['batch_size'],
            shuffle=True
        )
        
        # Step 5: Load and setup model
        logger.info(f"Loading base model: {config['model_name']}")
        model = load_quantized_model(
            model_name=config['model_name'],
            device=config['device']
        )
        
        # Resize token embeddings if we added special tokens
        model.resize_token_embeddings(len(tokenizer))
        
        logger.info("Setting up LoRA adapter...")
        model = setup_lora_adapter(
            model=model,
            rank=config['lora_rank'],
            alpha=config['lora_alpha'],
            dropout=config['lora_dropout']
        )
        
        # Step 6: Train model
        logger.info("Starting training...")
        training_metrics = train_model(
            model=model,
            train_dataloader=train_dataloader,
            num_epochs=config['epochs'],
            learning_rate=config['learning_rate'],
            gradient_accumulation_steps=config['gradient_accumulation_steps'],
            warmup_steps=config['warmup_steps'],
            save_steps=config['save_steps'],
            output_dir=config['output'],
            memory_limit=config['memory_limit']
        )
        
        # Step 7: Save final adapter
        output_path = Path(config['output'])
        logger.info(f"Saving trained adapter to {output_path}")
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        
        # Save training metrics
        metrics_path = output_path / "training_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(training_metrics.__dict__, f, indent=2)
        
        # Log final results
        logger.info("Training completed successfully!")
        logger.info(f"Final training loss: {training_metrics.final_loss:.4f}")
        logger.info(f"Peak memory usage: {training_metrics.peak_memory_gb:.1f}GB")
        logger.info(f"Total training time: {training_metrics.total_time_minutes:.1f} minutes")
        logger.info(f"Adapter saved to: {output_path}")
        
        # Verify adapter size
        adapter_size_mb = sum(
            f.stat().st_size for f in output_path.rglob("*.bin")
        ) / (1024 * 1024)
        logger.info(f"Adapter size: {adapter_size_mb:.1f}MB")
        
        if adapter_size_mb > 50:
            logger.warning("Adapter size is larger than expected (>50MB)")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()