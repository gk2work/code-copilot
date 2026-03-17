"""Unit tests for Data Module."""

import pytest
from data_module import FIMExample, apply_fim_transform


class TestFIMTransform:
    """Tests for FIM transformation function."""
    
    def test_basic_fim_transform(self):
        """Test basic FIM transformation."""
        code = "def hello():\n    print('world')\n    return True"
        result = apply_fim_transform(code, language="python", cursor_ratio=0.5)
        
        # Verify round-trip
        assert result.prefix + result.middle + result.suffix == code
        
        # Verify all components are non-empty
        assert len(result.prefix) > 0
        assert len(result.middle) > 0
        assert len(result.suffix) > 0
        
        # Verify language
        assert result.language == "python"
    
    def test_fim_transform_random_split(self):
        """Test FIM transformation with random split."""
        code = "function test() { return 42; }"
        result = apply_fim_transform(code, language="javascript")
        
        # Verify round-trip
        assert result.prefix + result.middle + result.suffix == code
        
        # Verify all components are non-empty
        assert len(result.prefix) > 0
        assert len(result.middle) > 0
        assert len(result.suffix) > 0
    
    def test_fim_transform_with_cursor_ratio(self):
        """Test FIM transformation with specific cursor ratio."""
        code = "x = 1\ny = 2\nz = 3"
        result = apply_fim_transform(code, language="python", cursor_ratio=0.3)
        
        # Verify round-trip
        assert result.prefix + result.middle + result.suffix == code

    
    def test_fim_transform_invalid_cursor_ratio(self):
        """Test FIM transformation with invalid cursor ratio."""
        code = "def test(): pass"
        
        # Too low
        with pytest.raises(ValueError):
            apply_fim_transform(code, cursor_ratio=0.05)
        
        # Too high
        with pytest.raises(ValueError):
            apply_fim_transform(code, cursor_ratio=0.95)
    
    def test_fim_transform_empty_code(self):
        """Test FIM transformation with empty code."""
        with pytest.raises(ValueError):
            apply_fim_transform("")
    
    def test_fim_transform_short_code(self):
        """Test FIM transformation with very short code."""
        code = "x=1"
        result = apply_fim_transform(code, language="python")
        
        # Verify round-trip even for short code
        assert result.prefix + result.middle + result.suffix == code
        assert len(result.prefix) > 0
        assert len(result.middle) > 0
        assert len(result.suffix) > 0


class TestFIMExample:
    """Tests for FIMExample data model."""
    
    def test_to_prompt(self):
        """Test FIM prompt formatting."""
        example = FIMExample(
            prefix="def hello():",
            middle="\n    print('world')",
            suffix="\n    return True",
            language="python"
        )
        
        prompt = example.to_prompt()
        expected = "<fim_prefix>def hello():<fim_suffix>\n    return True<fim_middle>"
        assert prompt == expected

    
    def test_validate_valid_example(self):
        """Test validation of valid FIM example."""
        example = FIMExample(
            prefix="def test():",
            middle="\n    pass",
            suffix="\n",
            language="python"
        )
        assert example.validate() is True
    
    def test_validate_empty_components(self):
        """Test validation with empty components."""
        # Empty prefix
        example = FIMExample(
            prefix="",
            middle="test",
            suffix="end",
            language="python"
        )
        assert example.validate() is False
        
        # Empty middle
        example = FIMExample(
            prefix="start",
            middle="",
            suffix="end",
            language="python"
        )
        assert example.validate() is False
        
        # Empty suffix
        example = FIMExample(
            prefix="start",
            middle="test",
            suffix="",
            language="python"
        )
        assert example.validate() is False
    
    def test_validate_unsupported_language(self):
        """Test validation with unsupported language."""
        example = FIMExample(
            prefix="test",
            middle="code",
            suffix="end",
            language="ruby"
        )
        assert example.validate() is False
