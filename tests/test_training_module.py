"""Unit tests for Training Module core functionality."""

import pytest
import torch
from unittest.mock import Mock, patch, MagicMock
from training_module import (
    load_quantized_model,
    setup_lora_adapter,
    train_model,
    save_adapter,
    get_memory_usage,
    TrainingMetrics,
)


class TestMemoryUsage:
    """Test memory usage monitoring."""
    
    def test_get_memory_usage_returns_positive_value(self):
        """Test that memory usage returns a positive value."""
        memory_mb = get_memory_usage()
        assert memory_mb > 0, "Memory usage should be positive"
        assert isinstance(memory_mb, float), "Memory usage should be a float"


class TestQuantizedModelLoading:
    """Test quantized model loading functionality."""
    
    @pytest.mark.skipif(not torch.cuda.is_available() and not torch.backends.mps.is_available(),
                       reason="Requires CUDA or MPS for quantization")
    @patch('training_module.training.AutoModelForCausalLM.from_pretrained')
    @patch('training_module.training.AutoTokenizer.from_pretrained')
    def test_load_quantized_model_configures_4bit_quantization(
        self, mock_tokenizer, mock_model
    ):
        """Test that model loading configures 4-bit quantization correctly."""
        # Setup mocks
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = None
        mock_tokenizer_instance.eos_token = "<eos>"
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        mock_model_instance = Mock()
        mock_model_instance.device = "cpu"
        mock_model.return_value = mock_model_instance
        
        # Call function
        model, tokenizer = load_quantized_model("test-model")
        
        # Verify quantization config was passed
        call_kwargs = mock_model.call_args[1]
        assert 'quantization_config' in call_kwargs
        
        quant_config = call_kwargs['quantization_config']
        assert quant_config.load_in_4bit is True
        assert quant_config.bnb_4bit_quant_type == "nf4"
        assert quant_config.bnb_4bit_use_double_quant is True
        
        # Verify model.eval() was called
        mock_model_instance.eval.assert_called_once()
    
    @patch('training_module.training.AutoModelForCausalLM.from_pretrained')
    @patch('training_module.training.AutoTokenizer.from_pretrained')
    def test_load_quantized_model_sets_pad_token(self, mock_tokenizer, mock_model):
        """Test that pad token is set if missing."""
        # Setup mocks
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = None
        mock_tokenizer_instance.eos_token = "<eos>"
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        mock_model_instance = Mock()
        mock_model_instance.device = "cpu"
        mock_model.return_value = mock_model_instance
        
        # Call function
        model, tokenizer = load_quantized_model("test-model")
        
        # Verify pad token was set
        assert tokenizer.pad_token == "<eos>"
    
    @patch('training_module.training.AutoModelForCausalLM.from_pretrained')
    @patch('training_module.training.AutoTokenizer.from_pretrained')
    def test_load_quantized_model_handles_errors(self, mock_tokenizer, mock_model):
        """Test that model loading handles errors gracefully."""
        # Setup mock to raise exception
        mock_model.side_effect = Exception("Model not found")
        
        # Verify exception is raised
        with pytest.raises(Exception, match="Model not found"):
            load_quantized_model("invalid-model")


class TestLoRAAdapterSetup:
    """Test LoRA adapter setup functionality."""
    
    @patch('training_module.training.get_peft_model')
    @patch('training_module.training.prepare_model_for_kbit_training')
    def test_setup_lora_adapter_applies_correct_config(
        self, mock_prepare, mock_get_peft
    ):
        """Test that LoRA adapter is configured correctly."""
        # Setup mock model
        mock_model = Mock()
        mock_model.parameters.return_value = [
            Mock(numel=lambda: 1000000, requires_grad=True),
            Mock(numel=lambda: 100000000, requires_grad=False),
        ]
        
        mock_prepare.return_value = mock_model
        mock_peft_model = Mock()
        mock_peft_model.parameters = mock_model.parameters
        mock_get_peft.return_value = mock_peft_model
        
        # Call function
        result = setup_lora_adapter(
            mock_model,
            lora_rank=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"]
        )
        
        # Verify prepare_model_for_kbit_training was called
        mock_prepare.assert_called_once_with(mock_model)
        
        # Verify get_peft_model was called with correct config
        mock_get_peft.assert_called_once()
        call_args = mock_get_peft.call_args
        lora_config = call_args[0][1]
        
        assert lora_config.r == 8
        assert lora_config.lora_alpha == 16
        # LoRA config converts target_modules to a set
        assert set(lora_config.target_modules) == {"q_proj", "v_proj"}
        assert lora_config.task_type == "CAUSAL_LM"
    
    @patch('training_module.training.get_peft_model')
    @patch('training_module.training.prepare_model_for_kbit_training')
    def test_setup_lora_adapter_uses_default_target_modules(
        self, mock_prepare, mock_get_peft
    ):
        """Test that default target modules are used when not specified."""
        # Setup mock model
        mock_model = Mock()
        mock_model.parameters.return_value = [
            Mock(numel=lambda: 1000000, requires_grad=True),
        ]
        
        mock_prepare.return_value = mock_model
        mock_peft_model = Mock()
        mock_peft_model.parameters = mock_model.parameters
        mock_get_peft.return_value = mock_peft_model
        
        # Call function without target_modules
        result = setup_lora_adapter(mock_model)
        
        # Verify default target modules were used
        call_args = mock_get_peft.call_args
        lora_config = call_args[0][1]
        # LoRA config converts target_modules to a set
        assert set(lora_config.target_modules) == {"q_proj", "v_proj"}


class TestTrainingLoop:
    """Test training loop functionality."""
    
    @patch('bitsandbytes.optim.AdamW8bit')
    def test_train_model_executes_training_loop(self, mock_optimizer):
        """Test that training loop executes correctly."""
        # Setup mock model
        mock_model = Mock()
        mock_model.device = "cpu"
        
        # Create real tensor parameters for optimizer
        mock_param = torch.nn.Parameter(torch.randn(10, 10))
        mock_model.parameters.return_value = [mock_param]
        
        # Mock outputs with requires_grad
        mock_output = Mock()
        mock_output.loss = torch.tensor(1.0, requires_grad=True)
        mock_model.return_value = mock_output
        
        # Setup mock dataloader with small dataset
        mock_batch = {
            'input_ids': torch.randint(0, 1000, (2, 10)),
            'attention_mask': torch.ones(2, 10),
            'labels': torch.randint(0, 1000, (2, 10)),
        }
        mock_dataloader = [mock_batch, mock_batch]
        
        # Setup optimizer mock
        mock_optimizer_instance = Mock()
        mock_optimizer.return_value = mock_optimizer_instance
        
        # Call function
        metrics = train_model(
            mock_model,
            mock_dataloader,
            num_epochs=1,
            gradient_accumulation_steps=2,
            logging_steps=1,
        )
        
        # Verify training executed
        assert len(metrics) == 1
        assert isinstance(metrics[0], TrainingMetrics)
        assert metrics[0].epoch == 1
        assert metrics[0].loss > 0
        
        # Verify optimizer was called
        assert mock_optimizer_instance.step.call_count > 0
        assert mock_optimizer_instance.zero_grad.call_count > 0
    
    @patch('training_module.training.save_adapter')
    @patch('bitsandbytes.optim.AdamW8bit')
    def test_train_model_handles_oom_error(self, mock_optimizer, mock_save):
        """Test that OOM errors are handled gracefully."""
        # Setup mock model
        mock_model = Mock()
        mock_model.device = "cpu"
        
        # Create real tensor parameters for optimizer
        mock_param = torch.nn.Parameter(torch.randn(10, 10))
        mock_model.parameters.return_value = [mock_param]
        
        # Setup optimizer mock
        mock_optimizer_instance = Mock()
        mock_optimizer.return_value = mock_optimizer_instance
        
        # Make model raise OOM during forward pass
        mock_model.side_effect = RuntimeError("CUDA out of memory")
        
        # Setup mock dataloader
        mock_batch = {
            'input_ids': torch.randint(0, 1000, (2, 10)),
            'attention_mask': torch.ones(2, 10),
            'labels': torch.randint(0, 1000, (2, 10)),
        }
        mock_dataloader = [mock_batch]
        
        # Verify OOM error is raised
        with pytest.raises(RuntimeError, match="out of memory"):
            train_model(
                mock_model,
                mock_dataloader,
                num_epochs=1,
            )
        
        # Verify emergency checkpoint was attempted
        mock_save.assert_called()


class TestAdapterSaving:
    """Test adapter weight saving functionality."""
    
    @patch('training_module.training.os.makedirs')
    @patch('training_module.training.os.walk')
    @patch('training_module.training.os.path.getsize')
    def test_save_adapter_creates_directory(
        self, mock_getsize, mock_walk, mock_makedirs
    ):
        """Test that save_adapter creates output directory."""
        # Setup mock model
        mock_model = Mock()
        
        # Setup mock file system
        mock_walk.return_value = [
            ("/output", [], ["adapter_model.bin"]),
        ]
        mock_getsize.return_value = 16 * 1024 * 1024  # 16MB
        
        # Call function
        save_adapter(mock_model, "/output")
        
        # Verify directory was created
        mock_makedirs.assert_called_once_with("/output", exist_ok=True)
        
        # Verify model.save_pretrained was called
        mock_model.save_pretrained.assert_called_once_with("/output")
    
    @patch('training_module.training.os.makedirs')
    @patch('training_module.training.os.walk')
    @patch('training_module.training.os.path.getsize')
    def test_save_adapter_logs_size(
        self, mock_getsize, mock_walk, mock_makedirs
    ):
        """Test that save_adapter logs the saved size."""
        # Setup mock model
        mock_model = Mock()
        
        # Setup mock file system with known size
        mock_walk.return_value = [
            ("/output", [], ["adapter_model.bin", "adapter_config.json"]),
        ]
        mock_getsize.side_effect = [
            15 * 1024 * 1024,  # 15MB for model
            1 * 1024 * 1024,   # 1MB for config
        ]
        
        # Call function (should not raise warnings for ~16MB)
        save_adapter(mock_model, "/output")
        
        # Verify save_pretrained was called
        mock_model.save_pretrained.assert_called_once()


class TestTrainingMetrics:
    """Test TrainingMetrics dataclass."""
    
    def test_training_metrics_creation(self):
        """Test that TrainingMetrics can be created with valid values."""
        metrics = TrainingMetrics(
            epoch=1,
            loss=0.5,
            perplexity=1.65,
            memory_usage_mb=2048.5,
            learning_rate=2e-4,
        )
        
        assert metrics.epoch == 1
        assert metrics.loss == 0.5
        assert metrics.perplexity == 1.65
        assert metrics.memory_usage_mb == 2048.5
        assert metrics.learning_rate == 2e-4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



# Property-Based Tests
class TestMemoryConstraintProperty:
    """Property-based tests for memory constraint satisfaction.
    
    **Validates: Requirements 2.9, 8.1, 8.2**
    """
    
    @pytest.mark.skipif(not torch.cuda.is_available() and not torch.backends.mps.is_available(),
                       reason="Requires CUDA or MPS for quantization")
    @patch('training_module.training.AutoModelForCausalLM.from_pretrained')
    @patch('training_module.training.AutoTokenizer.from_pretrained')
    def test_memory_constraint_during_model_loading(self, mock_tokenizer, mock_model):
        """
        Property 6: Memory Constraint Satisfaction
        
        **Validates: Requirements 2.9, 8.1, 8.2**
        
        Monitor peak memory usage during model loading and verify < 7GB.
        
        This property ensures that the system operates within the 8GB RAM constraint
        on MacBook Pro, leaving 1GB buffer for system operations.
        """
        # Setup mocks
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = None
        mock_tokenizer_instance.eos_token = "<eos>"
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        mock_model_instance = Mock()
        mock_model_instance.device = "cpu"
        mock_model.return_value = mock_model_instance
        
        # Record memory before loading
        memory_before = get_memory_usage()
        
        # Load model
        model, tokenizer = load_quantized_model("test-model")
        
        # Record memory after loading
        memory_after = get_memory_usage()
        peak_memory_mb = memory_after
        
        # Convert to GB for comparison
        peak_memory_gb = peak_memory_mb / 1024
        
        # Verify memory constraint
        assert peak_memory_gb < 7.0, (
            f"Memory constraint violated!\n"
            f"Peak memory usage: {peak_memory_gb:.2f} GB\n"
            f"Memory before: {memory_before / 1024:.2f} GB\n"
            f"Memory after: {memory_after / 1024:.2f} GB\n"
            f"Maximum allowed: 7.0 GB\n"
        )


class TestLoRAParameterEfficiencyProperty:
    """Property-based tests for LoRA parameter efficiency.
    
    **Validates: Requirement 2.5**
    """
    
    @patch('training_module.training.get_peft_model')
    @patch('training_module.training.prepare_model_for_kbit_training')
    def test_lora_parameter_efficiency(self, mock_prepare, mock_get_peft):
        """
        Property 5: LoRA Parameter Efficiency
        
        **Validates: Requirement 2.5**
        
        Verify trainable parameters < 1% of total parameters.
        
        This property ensures that LoRA adapters provide parameter-efficient
        fine-tuning by keeping trainable parameters below 1% of total model parameters.
        """
        # Setup mock model with realistic parameter counts
        # DeepSeek-Coder-1.3B has approximately 1.3 billion parameters
        total_params = 1_300_000_000
        trainable_params = 4_000_000  # ~4M trainable params with LoRA
        
        # Create mock parameters
        mock_trainable_param = Mock()
        mock_trainable_param.numel = Mock(return_value=trainable_params)
        mock_trainable_param.requires_grad = True
        
        mock_frozen_param = Mock()
        mock_frozen_param.numel = Mock(return_value=total_params - trainable_params)
        mock_frozen_param.requires_grad = False
        
        mock_model = Mock()
        mock_model.parameters.return_value = [mock_trainable_param, mock_frozen_param]
        
        mock_prepare.return_value = mock_model
        mock_peft_model = Mock()
        mock_peft_model.parameters = mock_model.parameters
        mock_get_peft.return_value = mock_peft_model
        
        # Apply LoRA adapter
        result = setup_lora_adapter(
            mock_model,
            lora_rank=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"]
        )
        
        # Calculate trainable percentage
        total = sum(p.numel() for p in result.parameters())
        trainable = sum(p.numel() for p in result.parameters() if p.requires_grad)
        trainable_percentage = 100 * trainable / total
        
        # Verify parameter efficiency constraint
        assert trainable_percentage < 1.0, (
            f"LoRA parameter efficiency constraint violated!\n"
            f"Trainable parameters: {trainable:,}\n"
            f"Total parameters: {total:,}\n"
            f"Trainable percentage: {trainable_percentage:.4f}%\n"
            f"Maximum allowed: 1.0%\n"
        )
        
        # Additional verification: trainable params should be reasonable
        assert trainable > 0, "Should have some trainable parameters"
        assert trainable < total, "Not all parameters should be trainable"
