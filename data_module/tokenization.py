"""Tokenization with DeepSeek tokenizer."""

from typing import Dict, Any, Optional
from datasets import Dataset
from transformers import AutoTokenizer


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int = 2048,
    apply_fim: bool = True
) -> Dataset:
    """
    Tokenize dataset using DeepSeek tokenizer with FIM special tokens.

    Args:
        dataset: Dataset containing FIM examples or raw code
        tokenizer: DeepSeek tokenizer instance
        max_length: Maximum sequence length in tokens
        apply_fim: Whether to apply FIM formatting

    Returns:
        Tokenized dataset ready for training

    Preconditions:
        - dataset contains 'text' or FIM fields
        - tokenizer is DeepSeek tokenizer with FIM tokens
        - max_length > 0

    Postconditions:
        - Returns dataset with tokenized examples
        - All sequences have length <= max_length
        - FIM special tokens are properly applied
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    
    def tokenize_function(examples: Dict[str, Any]) -> Dict[str, Any]:
        """Tokenize a batch of examples."""
        # Check if we have FIM-formatted text or need to format it
        if "text" in examples:
            texts = examples["text"]
        elif "prefix" in examples and "middle" in examples and "suffix" in examples:
            # Format as FIM prompt
            texts = [
                f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>{middle}"
                for prefix, middle, suffix in zip(
                    examples["prefix"],
                    examples["middle"],
                    examples["suffix"]
                )
            ]
        else:
            raise ValueError("Dataset must contain 'text' or FIM fields (prefix, middle, suffix)")
        
        # Tokenize
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,  # Dynamic padding will be applied in dataloader
            return_tensors=None
        )
        
        # Add labels (for causal language modeling, labels = input_ids)
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    # Apply tokenization
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )
    
    # Filter out examples that are too long
    tokenized_dataset = tokenized_dataset.filter(
        lambda x: len(x["input_ids"]) <= max_length,
        desc="Filtering long sequences"
    )
    
    return tokenized_dataset


def create_dataloaders(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0
):
    """
    Create memory-efficient dataloaders with dynamic padding.

    Args:
        dataset: Tokenized dataset
        tokenizer: Tokenizer for padding
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes

    Returns:
        DataLoader with dynamic padding

    Preconditions:
        - dataset is tokenized
        - batch_size > 0

    Postconditions:
        - Returns DataLoader with batching and dynamic padding
        - Padding is applied per-batch for memory efficiency
    """
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForLanguageModeling
    
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    
    # Create data collator for dynamic padding
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal language modeling (not masked LM)
        pad_to_multiple_of=8  # Pad to multiple of 8 for efficiency
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=data_collator,
        num_workers=num_workers,
        pin_memory=False  # Disable for CPU/MPS
    )
    
    return dataloader
