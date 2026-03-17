"""Training Module - Core functionality for model fine-tuning with memory-efficient techniques.

This module implements:
- Quantized model loading with 4-bit quantization
- LoRA adapter setup for parameter-efficient fine-tuning
- Training loop with memory optimizations
- Adapter weight saving
- Error handling for OOM scenarios
"""

import os
import sys
import logging
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training,
)
from torch.utils.data import DataLoader
import psutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    epoch: int
    loss: float
    perplexity: float
    memory_usage_mb: float
    learning_rate: float


def get_memory_usage() -> float:
    """Get current memory usage in MB.
    
    Returns:
        Current memory usage in megabytes
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def load_quantized_model(
    model_name: str = "deepseek-ai/deepseek-coder-1.3b-base",
    device_map: str = "auto",
    trust_remote_code: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load DeepSeek model with 4-bit quantization for memory efficiency.
    
    This function loads the model with NF4 quantization and double quantization
    enabled, reducing memory footprint from ~5.2GB to ~658MB.
    
    Args:
        model_name: HuggingFace model identifier
        device_map: Device placement strategy ("auto", "cpu", "mps")
        trust_remote_code: Whether to trust remote code from HuggingFace
    
    Returns:
        Tuple of (quantized model, tokenizer)
    
    Preconditions:
        - model_name is valid HuggingFace model identifier
        - Sufficient RAM available (>2GB free for model loading)
        - BitsAndBytes library is installed and compatible with system
    
    Postconditions:
        - Returns model loaded in 4-bit precision
        - Model memory footprint is ~658MB (vs ~5.2GB for fp16)
        - Model is on correct device (CPU or MPS for Mac)
        - Model is in evaluation mode by default
        - All linear layers are quantized to 4-bit
    
    Requirements: 2.1, 2.2, 6.1, 6.2, 6.3
    """
    logger.info(f"Loading quantized model: {model_name}")
    logger.info(f"Memory usage before loading: {get_memory_usage():.2f} MB")
    
    # Configure 4-bit quantization with NF4 and double quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    
    try:
        # Load tokenizer
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        
        # Ensure tokenizer has pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with quantization
        logger.info("Loading model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch.float16,
        )
        
        # Set model to evaluation mode by default
        model.eval()
        
        memory_after = get_memory_usage()
        logger.info(f"Memory usage after loading: {memory_after:.2f} MB")
        logger.info(f"Model loaded successfully on device: {model.device}")
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


def setup_lora_adapter(
    model: AutoModelForCausalLM,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
) -> PeftModel:
    """Apply LoRA adapters to quantized model for parameter-efficient fine-tuning.
    
    This function configures and applies LoRA adapters with specified rank and alpha,
    targeting only query and value projection layers to minimize trainable parameters.
    
    Args:
        model: Base model (quantized)
        lora_rank: LoRA rank (r parameter)
        lora_alpha: LoRA scaling factor (alpha parameter)
        lora_dropout: Dropout probability for LoRA layers
        target_modules: List of module names to apply LoRA to
    
    Returns:
        PeftModel with LoRA adapters attached
    
    Preconditions:
        - model is loaded and quantized
        - lora_rank is between 1 and 64
        - target_modules are valid layer names in model
    
    Postconditions:
        - Returns PeftModel with LoRA adapters on target modules
        - Only ~4M parameters are trainable (vs 1.3B total)
        - Base model weights remain frozen
        - Adapter weights are initialized randomly
        - Model can be trained or used for inference
        - Memory overhead is minimal (~16MB for adapters)
    
    Requirements: 2.3, 2.4
    """
    logger.info("Setting up LoRA adapters...")
    logger.info(f"LoRA config: rank={lora_rank}, alpha={lora_alpha}, dropout={lora_dropout}")
    
    # Default target modules for DeepSeek (query and value projections)
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]
    
    logger.info(f"Target modules: {target_modules}")
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA adapters
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percentage = 100 * trainable_params / total_params
    
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable percentage: {trainable_percentage:.4f}%")
    
    # Verify trainable percentage is < 1%
    if trainable_percentage >= 1.0:
        logger.warning(f"Trainable percentage ({trainable_percentage:.4f}%) exceeds 1%!")
    
    return model


def train_model(
    model: PeftModel,
    train_dataloader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 4,
    max_grad_norm: float = 1.0,
    logging_steps: int = 10,
    save_steps: Optional[int] = None,
    output_dir: str = "./checkpoints",
) -> list[TrainingMetrics]:
    """Execute training loop with gradient checkpointing and memory optimizations.
    
    This function implements the main training loop with:
    - Gradient checkpointing to reduce memory usage
    - 8-bit AdamW optimizer for memory efficiency
    - Gradient accumulation for effective batch size
    - Training metrics logging (loss, perplexity, memory usage)
    
    Args:
        model: PeftModel with LoRA adapters
        train_dataloader: DataLoader with training data
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        gradient_accumulation_steps: Steps to accumulate gradients
        max_grad_norm: Maximum gradient norm for clipping
        logging_steps: Log metrics every N steps
        save_steps: Save checkpoint every N steps (None = no intermediate saves)
        output_dir: Directory to save checkpoints
    
    Returns:
        List of TrainingMetrics for each epoch
    
    Requirements: 2.6, 2.7, 11.4
    """
    logger.info("Starting training...")
    logger.info(f"Epochs: {num_epochs}, Learning rate: {learning_rate}")
    logger.info(f"Gradient accumulation steps: {gradient_accumulation_steps}")
    
    # Enable gradient checkpointing for memory efficiency
    model.enable_input_require_grads()
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")
    
    # Setup 8-bit AdamW optimizer
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        logger.info("Using 8-bit AdamW optimizer")
    except ImportError:
        logger.warning("bitsandbytes not available, using standard AdamW")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
        )
    
    # Training loop
    model.train()
    metrics_history = []
    global_step = 0
    
    os.makedirs(output_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        logger.info(f"{'='*50}")
        
        for step, batch in enumerate(train_dataloader):
            try:
                # Move batch to device
                batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                outputs = model(**batch)
                loss = outputs.loss / gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                epoch_loss += loss.item() * gradient_accumulation_steps
                num_batches += 1
                
                # Update weights every gradient_accumulation_steps
                if (step + 1) % gradient_accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    # Logging
                    if global_step % logging_steps == 0:
                        current_loss = epoch_loss / num_batches
                        perplexity = torch.exp(torch.tensor(current_loss)).item()
                        memory_mb = get_memory_usage()
                        
                        logger.info(
                            f"Step {global_step} | "
                            f"Loss: {current_loss:.4f} | "
                            f"Perplexity: {perplexity:.2f} | "
                            f"Memory: {memory_mb:.2f} MB"
                        )
                        
                        # Check memory usage
                        if memory_mb > 6000:  # 6GB warning threshold
                            logger.warning(f"High memory usage: {memory_mb:.2f} MB")
                    
                    # Save checkpoint
                    if save_steps and global_step % save_steps == 0:
                        checkpoint_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
                        save_adapter(model, checkpoint_dir)
                        logger.info(f"Checkpoint saved to {checkpoint_dir}")
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.error("Out of memory error during training!")
                    logger.error(f"Memory usage at failure: {get_memory_usage():.2f} MB")
                    logger.error(f"Batch size: {batch['input_ids'].shape[0]}")
                    logger.error(f"Sequence length: {batch['input_ids'].shape[1]}")
                    
                    # Save emergency checkpoint
                    emergency_dir = os.path.join(output_dir, "emergency_checkpoint")
                    try:
                        save_adapter(model, emergency_dir)
                        logger.info(f"Emergency checkpoint saved to {emergency_dir}")
                    except Exception as save_error:
                        logger.error(f"Failed to save emergency checkpoint: {save_error}")
                    
                    # Provide recommendations
                    logger.info("\nRecommendations to reduce memory usage:")
                    logger.info("1. Reduce batch size (current effective batch size: "
                              f"{batch['input_ids'].shape[0] * gradient_accumulation_steps})")
                    logger.info("2. Increase gradient accumulation steps")
                    logger.info("3. Reduce max sequence length")
                    logger.info("4. Enable more aggressive gradient checkpointing")
                    
                    raise
                else:
                    raise
        
        # Epoch metrics
        avg_loss = epoch_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        memory_mb = get_memory_usage()
        
        metrics = TrainingMetrics(
            epoch=epoch + 1,
            loss=avg_loss,
            perplexity=perplexity,
            memory_usage_mb=memory_mb,
            learning_rate=learning_rate,
        )
        metrics_history.append(metrics)
        
        logger.info(f"\nEpoch {epoch + 1} Summary:")
        logger.info(f"  Average Loss: {avg_loss:.4f}")
        logger.info(f"  Perplexity: {perplexity:.2f}")
        logger.info(f"  Memory Usage: {memory_mb:.2f} MB")
    
    logger.info("\nTraining completed!")
    return metrics_history


def save_adapter(
    model: PeftModel,
    output_path: str,
) -> None:
    """Save only LoRA adapter weights to disk.
    
    This function saves only the LoRA adapter weights (approximately 16MB),
    not the full model, for efficient storage and distribution.
    
    Args:
        model: PeftModel with LoRA adapters
        output_path: Directory path to save adapter weights
    
    Requirements: 2.8
    """
    logger.info(f"Saving LoRA adapter to {output_path}")
    
    os.makedirs(output_path, exist_ok=True)
    
    # Save adapter weights
    model.save_pretrained(output_path)
    
    # Check saved size
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(output_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)
    
    size_mb = total_size / (1024 * 1024)
    logger.info(f"Adapter saved successfully. Size: {size_mb:.2f} MB")
    
    # Verify size is approximately 16MB (allow some variance)
    if size_mb > 50:
        logger.warning(f"Adapter size ({size_mb:.2f} MB) is larger than expected (~16 MB)")
    
    logger.info(f"Adapter weights saved to: {output_path}")
