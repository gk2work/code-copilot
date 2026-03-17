"""Tests for tokenization functionality."""

import pytest
from datasets import Dataset
from data_module import FIMExample, apply_fim_transform


class TestTokenization:
    """Tests for tokenization functions."""
    
    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer for testing."""
        from unittest.mock import MagicMock
        
        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2
        
        # Mock tokenization
        def mock_call(texts, **kwargs):
            return {
                "input_ids": [[1, 2, 3, 4] for _ in texts],
                "attention_mask": [[1, 1, 1, 1] for _ in texts]
            }
        
        tokenizer.side_effect = mock_call
        return tokenizer
    
    def test_tokenize_dataset_with_text_field(self):
        """Test tokenization with text field."""
        from data_module.tokenization import tokenize_dataset
        from unittest.mock import MagicMock
        
        # Create mock dataset
        dataset = Dataset.from_dict({
            "text": [
                "<fim_prefix>def test():<fim_suffix>pass<fim_middle>\n    ",
                "<fim_prefix>x = <fim_suffix> + 1<fim_middle>5",
            ]
        })
        
        # Create mock tokenizer
        tokenizer = MagicMock()
        tokenizer.return_value = {
            "input_ids": [[1, 2, 3], [4, 5, 6]],
            "attention_mask": [[1, 1, 1], [1, 1, 1]]
        }

        
        # Tokenize
        result = tokenize_dataset(dataset, tokenizer, max_length=2048)
        
        # Verify tokenizer was called
        assert tokenizer.called
        
        # Verify result has required fields
        assert "input_ids" in result.column_names
        assert "labels" in result.column_names
    
    def test_tokenize_dataset_invalid_max_length(self):
        """Test tokenization with invalid max_length."""
        from data_module.tokenization import tokenize_dataset
        from unittest.mock import MagicMock
        
        dataset = Dataset.from_dict({"text": ["test"]})
        tokenizer = MagicMock()
        
        with pytest.raises(ValueError):
            tokenize_dataset(dataset, tokenizer, max_length=0)
        
        with pytest.raises(ValueError):
            tokenize_dataset(dataset, tokenizer, max_length=-1)
    
    def test_create_dataloaders_invalid_batch_size(self):
        """Test dataloader creation with invalid batch size."""
        from data_module.tokenization import create_dataloaders
        from unittest.mock import MagicMock
        
        dataset = Dataset.from_dict({
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]]
        })
        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        
        with pytest.raises(ValueError):
            create_dataloaders(dataset, tokenizer, batch_size=0)
        
        with pytest.raises(ValueError):
            create_dataloaders(dataset, tokenizer, batch_size=-1)
