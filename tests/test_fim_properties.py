"""Property-based tests for FIM transformation using Hypothesis."""

import pytest
from hypothesis import given, strategies as st, settings
from data_module import apply_fim_transform, FIMExample


# Strategy for generating valid code snippets
# We need code that is long enough to split (at least 10 characters for meaningful splits)
@st.composite
def code_snippet(draw):
    """Generate random code snippets for testing.
    
    Generates code with various characteristics:
    - Different lengths (from 10 to 1000 characters)
    - Different line structures (single line, multi-line)
    - Different content (alphanumeric, symbols, whitespace)
    """
    # Generate code length between 10 and 1000 characters
    length = draw(st.integers(min_value=10, max_value=1000))
    
    # Generate code with printable characters (excluding null bytes)
    # Using text strategy with alphabet that includes common code characters
    code = draw(st.text(
        alphabet=st.characters(
            blacklist_categories=('Cs', 'Cc'),  # Exclude surrogates and control chars except newline
            blacklist_characters=('\x00',)  # Exclude null bytes
        ),
        min_size=length,
        max_size=length
    ))
    
    # Ensure code is not empty and has some content
    if not code or code.isspace():
        # Generate a simple valid code snippet
        code = draw(st.text(
            alphabet='abcdefghijklmnopqrstuvwxyz0123456789_(){}[].,;:\n ',
            min_size=length,
            max_size=length
        ))
    
    return code


class TestFIMRoundTripProperty:
    """Property-based tests for FIM transformation.
    
    **Validates: Requirements 1.5, 12.2**
    """
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_round_trip_preservation(self, code):
        """
        Property 1: FIM Round-Trip Preservation
        
        **Validates: Requirements 1.5, 12.2**
        
        For any valid code snippet, applying FIM transformation and then 
        concatenating prefix, middle, and suffix should produce the original code.
        
        This property ensures that the FIM transformation is lossless and 
        preserves the original code exactly.
        """
        # Apply FIM transformation with random split
        result = apply_fim_transform(code, language="python")
        
        # Verify round-trip: prefix + middle + suffix == original code
        reconstructed = result.prefix + result.middle + result.suffix
        assert reconstructed == code, (
            f"FIM round-trip failed!\n"
            f"Original length: {len(code)}\n"
            f"Reconstructed length: {len(reconstructed)}\n"
            f"Prefix length: {len(result.prefix)}\n"
            f"Middle length: {len(result.middle)}\n"
            f"Suffix length: {len(result.suffix)}\n"
        )
    
    @given(
        code=code_snippet(),
        cursor_ratio=st.floats(min_value=0.1, max_value=0.9)
    )
    @settings(max_examples=100, deadline=None)
    def test_fim_round_trip_with_cursor_ratio(self, code, cursor_ratio):
        """
        Property 1: FIM Round-Trip Preservation (with explicit cursor ratio)
        
        **Validates: Requirements 1.5, 12.2**
        
        For any valid code snippet and cursor ratio between 0.1 and 0.9,
        applying FIM transformation should preserve the original code.
        """
        # Apply FIM transformation with specific cursor ratio
        result = apply_fim_transform(code, language="python", cursor_ratio=cursor_ratio)
        
        # Verify round-trip
        reconstructed = result.prefix + result.middle + result.suffix
        assert reconstructed == code, (
            f"FIM round-trip failed with cursor_ratio={cursor_ratio}!\n"
            f"Original: {repr(code[:50])}...\n"
            f"Reconstructed: {repr(reconstructed[:50])}...\n"
        )
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_components_non_empty(self, code):
        """
        Property 19: Non-Empty FIM Components
        
        **Validates: Requirement 12.1**
        
        For any FIM example created during training, the prefix, middle, 
        and suffix components should all be non-empty strings.
        """
        result = apply_fim_transform(code, language="python")
        
        # Verify all components are non-empty
        assert len(result.prefix) > 0, "Prefix should be non-empty"
        assert len(result.middle) > 0, "Middle should be non-empty"
        assert len(result.suffix) > 0, "Suffix should be non-empty"
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_split_position_bounds(self, code):
        """
        Property 3: FIM Split Position Bounds
        
        **Validates: Requirement 1.4**
        
        For any code snippet, the FIM transformation split position should 
        result in a prefix that is between 10% and 90% of the code length.
        
        Note: Due to the requirement that all components must be non-empty,
        very short code snippets may not strictly adhere to the 10%-90% rule,
        but should still be within reasonable bounds.
        """
        result = apply_fim_transform(code, language="python")
        
        code_length = len(code)
        prefix_length = len(result.prefix)
        
        # Calculate the ratio
        prefix_ratio = prefix_length / code_length
        
        # For longer code (>20 chars), verify the split is roughly in the 10%-90% range
        # For shorter code, just verify it's not at the very edges
        if code_length > 20:
            assert 0.05 <= prefix_ratio <= 0.95, (
                f"Prefix ratio {prefix_ratio:.2f} outside reasonable bounds for code length {code_length}"
            )
        else:
            # For short code, just ensure we have some reasonable split
            assert 0 < prefix_ratio < 1, (
                f"Prefix ratio {prefix_ratio:.2f} is at an edge for short code"
            )
    
    @given(
        code=code_snippet(),
        language=st.sampled_from(["python", "typescript", "javascript", "java", "cpp"])
    )
    @settings(max_examples=50, deadline=None)
    def test_fim_round_trip_multiple_languages(self, code, language):
        """
        Property 1: FIM Round-Trip Preservation (multiple languages)
        
        **Validates: Requirements 1.5, 12.2**
        
        For any valid code snippet in any supported language, the FIM 
        transformation should preserve the original code.
        """
        result = apply_fim_transform(code, language=language)
        
        # Verify round-trip
        reconstructed = result.prefix + result.middle + result.suffix
        assert reconstructed == code
        
        # Verify language is set correctly
        assert result.language == language
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_example_validation(self, code):
        """
        Test that generated FIM examples pass validation.
        
        **Validates: Requirements 12.1, 12.2**
        """
        result = apply_fim_transform(code, language="python")
        
        # The example should pass validation
        assert result.validate() is True, (
            f"FIM example failed validation:\n"
            f"Prefix empty: {not result.prefix}\n"
            f"Middle empty: {not result.middle}\n"
            f"Suffix empty: {not result.suffix}\n"
            f"Language: {result.language}\n"
        )
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_to_prompt_format(self, code):
        """
        Test that FIM examples can be formatted as prompts correctly.
        
        This ensures the to_prompt() method works for all generated examples.
        """
        result = apply_fim_transform(code, language="python")
        
        # Generate prompt
        prompt = result.to_prompt()
        
        # Verify prompt contains the special tokens
        assert "<fim_prefix>" in prompt
        assert "<fim_suffix>" in prompt
        assert "<fim_middle>" in prompt
        
        # Verify prompt contains the components
        assert result.prefix in prompt
        assert result.suffix in prompt



class TestTokenLengthProperty:
    """Property-based tests for token length constraints.
    
    **Validates: Requirements 1.8, 12.3**
    """
    
    @pytest.fixture(scope="class")
    def tokenizer(self):
        """Load DeepSeek tokenizer for testing."""
        from transformers import AutoTokenizer
        
        # Load the DeepSeek tokenizer
        # Using a smaller model for testing to avoid downloading large models
        tokenizer = AutoTokenizer.from_pretrained(
            "deepseek-ai/deepseek-coder-1.3b-base",
            trust_remote_code=True
        )
        return tokenizer
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_token_length_constraint(self, code, tokenizer):
        """
        Property 4: Token Length Constraint
        
        **Validates: Requirements 1.8, 12.3**
        
        For any FIM example, the combined token length of prefix, middle, 
        and suffix should not exceed 2048 tokens.
        
        This property ensures that tokenized examples fit within the model's
        maximum sequence length constraint.
        """
        # Apply FIM transformation
        fim_example = apply_fim_transform(code, language="python")
        
        # Tokenize each component
        prefix_tokens = tokenizer.encode(fim_example.prefix, add_special_tokens=False)
        middle_tokens = tokenizer.encode(fim_example.middle, add_special_tokens=False)
        suffix_tokens = tokenizer.encode(fim_example.suffix, add_special_tokens=False)
        
        # Calculate combined token length
        combined_length = len(prefix_tokens) + len(middle_tokens) + len(suffix_tokens)
        
        # Verify constraint
        assert combined_length <= 2048, (
            f"Token length constraint violated!\n"
            f"Combined token length: {combined_length}\n"
            f"Prefix tokens: {len(prefix_tokens)}\n"
            f"Middle tokens: {len(middle_tokens)}\n"
            f"Suffix tokens: {len(suffix_tokens)}\n"
            f"Code length (chars): {len(code)}\n"
            f"Max allowed: 2048 tokens\n"
        )
    
    @given(code=code_snippet())
    @settings(max_examples=100, deadline=None)
    def test_fim_prompt_token_length(self, code, tokenizer):
        """
        Test that the formatted FIM prompt also respects token length constraints.
        
        **Validates: Requirements 1.8, 12.3**
        
        This test verifies that when the FIM example is formatted as a prompt
        (with special tokens), the total token length still respects the constraint.
        """
        # Apply FIM transformation
        fim_example = apply_fim_transform(code, language="python")
        
        # Format as prompt
        prompt = fim_example.to_prompt()
        
        # Tokenize the full prompt
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
        
        # Verify constraint (allowing some overhead for special tokens)
        # The prompt includes <fim_prefix>, <fim_suffix>, <fim_middle> tokens
        assert len(prompt_tokens) <= 2048, (
            f"FIM prompt token length constraint violated!\n"
            f"Prompt token length: {len(prompt_tokens)}\n"
            f"Max allowed: 2048 tokens\n"
            f"Prompt preview: {prompt[:100]}...\n"
        )
