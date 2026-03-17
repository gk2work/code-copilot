# Training Module

The Training Module implements memory-efficient fine-tuning of the DeepSeek-Coder-1.3B model using 4-bit quantization and LoRA (Low-Rank Adaptation) adapters. It is designed to operate within 8GB RAM constraints on resource-limited hardware like MacBook Pro.

## Features

- **4-bit Quantization**: Reduces model memory from ~5.2GB to ~658MB using NF4 quantization
- **LoRA Adapters**: Parameter-efficient fine-tuning with < 1% trainable parameters
- **Memory Optimizations**: Gradient checkpointing and 8-bit AdamW optimizer
- **OOM Error Handling**: Graceful handling of out-of-memory errors with checkpoint saving
- **Training Metrics**: Comprehensive logging of loss, perplexity, and memory usage

## Core Functions

### `load_quantized_model()`

Loads the DeepSeek model with 4-bit quantization for memory efficiency.

```python
from training_module import load_quantized_model

model, tokenizer = load_quantized_model(
    model_name="deepseek-ai/deepseek-coder-1.3b-base",
    device_map="auto",
)
```

**Parameters:**

- `model_name`: HuggingFace model identifier
- `device_map`: Device placement strategy ("auto", "cpu", "mps")
- `trust_remote_code`: Whether to trust remote code from HuggingFace

**Returns:**

- Tuple of (quantized model, tokenizer)

**Requirements:** 2.1, 2.2, 6.1, 6.2, 6.3

### `setup_lora_adapter()`

Applies LoRA adapters to the quantized model for parameter-efficient fine-tuning.

```python
from training_module import setup_lora_adapter

model = setup_lora_adapter(
    model,
    lora_rank=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
)
```

**Parameters:**

- `model`: Base model (quantized)
- `lora_rank`: LoRA rank (r parameter)
- `lora_alpha`: LoRA scaling factor (alpha parameter)
- `lora_dropout`: Dropout probability for LoRA layers
- `target_modules`: List of module names to apply LoRA to

**Returns:**

- PeftModel with LoRA adapters attached

**Requirements:** 2.3, 2.4

### `train_model()`

Executes the training loop with gradient checkpointing and memory optimizations.

```python
from training_module import train_model

metrics = train_model(
    model,
    train_dataloader,
    num_epochs=3,
    learning_rate=2e-4,
    gradient_accumulation_steps=4,
)
```

**Parameters:**

- `model`: PeftModel with LoRA adapters
- `train_dataloader`: DataLoader with training data
- `num_epochs`: Number of training epochs
- `learning_rate`: Learning rate for optimizer
- `gradient_accumulation_steps`: Steps to accumulate gradients
- `max_grad_norm`: Maximum gradient norm for clipping
- `logging_steps`: Log metrics every N steps
- `save_steps`: Save checkpoint every N steps
- `output_dir`: Directory to save checkpoints

**Returns:**

- List of TrainingMetrics for each epoch

**Requirements:** 2.6, 2.7, 11.4

### `save_adapter()`

Saves only the LoRA adapter weights to disk (approximately 16MB).

```python
from training_module import save_adapter

save_adapter(model, "./deepseek-adapters")
```

**Parameters:**

- `model`: PeftModel with LoRA adapters
- `output_path`: Directory path to save adapter weights

**Requirements:** 2.8

## Memory Optimization Techniques

The Training Module employs several techniques to operate within 8GB RAM:

1. **4-bit Quantization**: Reduces model size by 87% (5.2GB → 658MB)
2. **LoRA Adapters**: Only ~4M trainable parameters (< 1% of total)
3. **Gradient Checkpointing**: Trades compute for memory (2-3x reduction)
4. **8-bit Optimizer**: Reduces optimizer state memory by 50%
5. **Gradient Accumulation**: Maintains effective batch size with smaller batches

## Error Handling

### Out of Memory (OOM) Errors

When OOM errors occur during training, the module:

1. Catches the exception and logs memory usage at failure point
2. Saves an emergency checkpoint
3. Provides recommendations for reducing memory usage:
   - Reduce batch size
   - Increase gradient accumulation steps
   - Reduce max sequence length
   - Enable more aggressive gradient checkpointing

**Requirements:** 7.1, 7.2

## Example Usage

See `examples/training_module_example.py` for a complete example.

```python
from training_module import (
    load_quantized_model,
    setup_lora_adapter,
    train_model,
    save_adapter,
)

# Load quantized model
model, tokenizer = load_quantized_model(
    "deepseek-ai/deepseek-coder-1.3b-base"
)

# Setup LoRA adapters
model = setup_lora_adapter(model, lora_rank=8, lora_alpha=16)

# Train model
metrics = train_model(
    model,
    train_dataloader,
    num_epochs=3,
    learning_rate=2e-4,
)

# Save adapter
save_adapter(model, "./deepseek-adapters")
```

## Testing

Run unit tests with:

```bash
pytest tests/test_training_module.py -v
```

## Dependencies

- `torch>=2.0.0`: PyTorch for model training
- `transformers>=4.35.0`: HuggingFace transformers
- `peft>=0.7.0`: Parameter-Efficient Fine-Tuning (LoRA)
- `bitsandbytes>=0.41.0`: 4-bit quantization
- `psutil`: Memory usage monitoring

## Performance Metrics

- **Model Memory**: ~658MB (quantized)
- **Adapter Size**: ~16MB
- **Trainable Parameters**: < 1% of total (< 13M out of 1.3B)
- **Peak Training Memory**: < 7GB
- **Training Speed**: Depends on hardware and batch size

## Integration

The Training Module integrates with:

- **Data Module**: Provides training data with FIM transformation
- **Model Serving Module**: Loads saved adapters for inference
- **Context Retrieval Module**: (Optional) Can be used during training for context-aware fine-tuning

## Next Steps

1. Integrate with Data Module for real training data
2. Run training with your dataset
3. Use saved adapter in Model Serving Module for inference
4. Monitor training metrics and adjust hyperparameters as needed
