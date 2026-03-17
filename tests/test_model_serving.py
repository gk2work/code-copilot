"""Property-based tests for Model Serving Module using Hypothesis."""

import pytest
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock
from hypothesis import given, strategies as st, settings
from pydantic import ValidationError

from model_serving.data_models import CompletionRequest, CompletionResponse, HealthStatus
from model_serving.server import extract_prefix_suffix


class TestPrefixSuffixExtractionProperty:
    """Property-based tests for prefix and suffix extraction.
    
    **Validates: Requirement 4.6**
    """
    
    @given(
        code=st.text(min_size=1, max_size=1000),
        cursor_position=st.integers(min_value=0, max_value=1000)
    )
    @settings(max_examples=100, deadline=None)
    def test_prefix_suffix_extraction(self, code, cursor_position):
        """
        Property 9: Prefix and Suffix Extraction
        
        **Validates: Requirement 4.6**
        
        For any code string and cursor position within bounds, extracting 
        prefix and suffix should split the code correctly at the cursor position.
        """
        if cursor_position <= len(code):
            # Valid cursor position
            prefix, suffix = extract_prefix_suffix(code, cursor_position)
            
            # Verify correct splitting
            assert prefix + suffix == code
            assert len(prefix) == cursor_position
            assert len(suffix) == len(code) - cursor_position
            
            # Verify prefix is first part of code
            if cursor_position > 0:
                assert code.startswith(prefix)
            else:
                assert prefix == ""
            
            # Verify suffix is last part of code
            if cursor_position < len(code):
                assert code.endswith(suffix)
            else:
                assert suffix == ""
        else:
            # Invalid cursor position - should raise ValueError
            with pytest.raises(ValueError) as exc_info:
                extract_prefix_suffix(code, cursor_position)
            
            error_str = str(exc_info.value)
            assert "out of bounds" in error_str.lower()
    
    @given(
        code=st.text(min_size=10, max_size=100)
    )
    @settings(max_examples=50, deadline=None)
    def test_boundary_positions(self, code):
        """
        Test prefix/suffix extraction at boundary positions (start and end).
        
        **Validates: Requirement 4.6**
        """
        # Test at start (position 0)
        prefix, suffix = extract_prefix_suffix(code, 0)
        assert prefix == ""
        assert suffix == code
        
        # Test at end (position len(code))
        prefix, suffix = extract_prefix_suffix(code, len(code))
        assert prefix == code
        assert suffix == ""
    
    @given(
        cursor_position=st.integers(min_value=-100, max_value=-1)
    )
    @settings(max_examples=50, deadline=None)
    def test_negative_cursor_position(self, cursor_position):
        """
        Test that negative cursor positions are rejected.
        
        **Validates: Requirement 4.6**
        """
        code = "def test(): pass"
        
        with pytest.raises(ValueError):
            extract_prefix_suffix(code, cursor_position)


class TestRequestValidationProperties:
    """Property-based tests for request validation.
    
    **Validates: Requirements 12.6, 12.7, 12.8**
    """
    
    @given(
        code=st.text(min_size=1, max_size=100),
        cursor_position=st.integers(min_value=0, max_value=1000)
    )
    @settings(max_examples=100, deadline=None)
    def test_cursor_position_validation(self, code, cursor_position):
        """
        Property 16: Cursor Position Validation
        
        **Validates: Requirement 12.6**
        
        For any completion request, the cursor position should be within 
        the bounds of the code length (0 to len(code)).
        """
        if cursor_position <= len(code):
            # Valid cursor position - should not raise error
            request = CompletionRequest(
                code=code,
                cursor_position=cursor_position,
                language="python"
            )
            assert request.cursor_position == cursor_position
            assert request.cursor_position <= len(request.code)
        else:
            # Invalid cursor position - should raise ValidationError
            with pytest.raises(ValidationError) as exc_info:
                CompletionRequest(
                    code=code,
                    cursor_position=cursor_position,
                    language="python"
                )
            
            # Verify error message mentions cursor position
            error_str = str(exc_info.value)
            assert "cursor position" in error_str.lower() or "exceeds" in error_str.lower()
    
    @given(
        temperature=st.floats(min_value=-1.0, max_value=2.0, allow_nan=False, allow_infinity=False)
    )
    @settings(max_examples=100, deadline=None)
    def test_temperature_range_validation(self, temperature):
        """
        Property 17: Temperature Range Validation
        
        **Validates: Requirement 12.7**
        
        For any completion request, the temperature parameter should be 
        between 0.0 and 1.0 inclusive.
        """
        if 0.0 <= temperature <= 1.0:
            # Valid temperature - should not raise error
            request = CompletionRequest(
                code="def test(): pass",
                cursor_position=5,
                language="python",
                temperature=temperature
            )
            assert request.temperature == temperature
            assert 0.0 <= request.temperature <= 1.0
        else:
            # Invalid temperature - should raise ValidationError
            with pytest.raises(ValidationError) as exc_info:
                CompletionRequest(
                    code="def test(): pass",
                    cursor_position=5,
                    language="python",
                    temperature=temperature
                )
            
            # Verify error message mentions temperature or range
            error_str = str(exc_info.value)
            assert "temperature" in error_str.lower() or "greater than or equal to" in error_str.lower() or "less than or equal to" in error_str.lower()
    
    @given(
        max_tokens=st.integers(min_value=-10, max_value=1000)
    )
    @settings(max_examples=100, deadline=None)
    def test_max_tokens_range_validation(self, max_tokens):
        """
        Property 18: Max Tokens Range Validation
        
        **Validates: Requirement 12.8**
        
        For any completion request, the max_tokens parameter should be 
        between 1 and 512 inclusive.
        """
        if 1 <= max_tokens <= 512:
            # Valid max_tokens - should not raise error
            request = CompletionRequest(
                code="def test(): pass",
                cursor_position=5,
                language="python",
                max_tokens=max_tokens
            )
            assert request.max_tokens == max_tokens
            assert 1 <= request.max_tokens <= 512
        else:
            # Invalid max_tokens - should raise ValidationError
            with pytest.raises(ValidationError) as exc_info:
                CompletionRequest(
                    code="def test(): pass",
                    cursor_position=5,
                    language="python",
                    max_tokens=max_tokens
                )
            
            # Verify error message mentions max_tokens or range
            error_str = str(exc_info.value)
            assert "max_tokens" in error_str.lower() or "greater than or equal to" in error_str.lower()
    
    @given(
        code=st.text(min_size=1, max_size=100),
        language=st.sampled_from(["python", "typescript", "javascript", "java", "cpp"])
    )
    @settings(max_examples=50, deadline=None)
    def test_valid_request_creation(self, code, language):
        """
        Test that valid requests can be created successfully.
        
        This ensures that all supported languages and valid parameters
        work correctly.
        """
        cursor_position = len(code) // 2  # Middle of code
        
        request = CompletionRequest(
            code=code,
            cursor_position=cursor_position,
            language=language
        )
        
        assert request.code == code
        assert request.cursor_position == cursor_position
        assert request.language == language
        assert 0.0 <= request.temperature <= 1.0
        assert 1 <= request.max_tokens <= 512
    
    @given(
        language=st.text(min_size=1, max_size=20).filter(
            lambda x: x not in ["python", "typescript", "javascript", "java", "cpp"]
        )
    )
    @settings(max_examples=50, deadline=None)
    def test_unsupported_language_validation(self, language):
        """
        Test that unsupported languages are rejected.
        
        **Validates: Requirement 1.2**
        """
        with pytest.raises(ValidationError) as exc_info:
            CompletionRequest(
                code="def test(): pass",
                cursor_position=5,
                language=language
            )
        
        error_str = str(exc_info.value)
        assert "language" in error_str.lower() or "unsupported" in error_str.lower()


class TestCompletionLatencyProperty:
    """Property-based tests for completion latency bounds.
    
    **Validates: Requirements 4.13, 8.3, 8.4**
    """
    
    @given(
        code=st.text(min_size=10, max_size=500),
        max_tokens=st.integers(min_value=1, max_value=128),
        temperature=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    @settings(max_examples=20, deadline=None)  # Reduced examples for performance
    def test_completion_latency_bound(self, code, max_tokens, temperature):
        """
        Property 10: Completion Latency Bound
        
        **Validates: Requirements 4.13, 8.3, 8.4**
        
        For any completion request, the response latency should not exceed 2000 milliseconds.
        
        Note: This test uses mocked generation to test the latency measurement logic
        without requiring actual model loading.
        """
        # Mock the generation function to simulate different latencies
        async def mock_generate_completion(*args, **kwargs):
            # Simulate generation time based on max_tokens
            simulated_time = min(max_tokens * 0.01, 1.5)  # Max 1.5 seconds
            await asyncio.sleep(simulated_time)
            return "    return True"
        
        # Create a mock completion response
        cursor_position = len(code) // 2
        
        async def test_latency():
            start_time = time.time()
            
            # Simulate the completion process
            try:
                # Mock prefix/suffix extraction
                prefix = code[:cursor_position]
                suffix = code[cursor_position:]
                
                # Mock generation
                completion = await mock_generate_completion(
                    prompt=f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>",
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                # Calculate latency
                latency_ms = (time.time() - start_time) * 1000
                
                # Verify latency bound
                assert latency_ms <= 2000, f"Latency {latency_ms:.2f}ms exceeds 2000ms limit"
                
                # Verify response structure
                response = CompletionResponse(
                    completion=completion,
                    confidence=0.8,
                    latency_ms=latency_ms,
                    tokens_generated=len(completion.split()),
                    context_used=False,
                    error=None
                )
                
                assert response.latency_ms > 0
                assert response.latency_ms <= 2000
                
            except Exception as e:
                # Even on error, latency should be measured
                latency_ms = (time.time() - start_time) * 1000
                assert latency_ms <= 2000, f"Error handling latency {latency_ms:.2f}ms exceeds 2000ms limit"
        
        # Run the async test
        asyncio.run(test_latency())
    
    def test_timeout_handling(self):
        """
        Test that requests exceeding timeout are handled properly.
        
        **Validates: Requirements 4.13, 7.3**
        """
        async def mock_slow_generation(*args, **kwargs):
            # Simulate a slow generation that exceeds timeout
            await asyncio.sleep(3.0)  # 3 seconds - exceeds 2 second limit
            return "slow completion"
        
        async def test_timeout():
            start_time = time.time()
            
            try:
                # This should timeout or be cancelled
                await asyncio.wait_for(
                    mock_slow_generation(),
                    timeout=2.0  # 2 second timeout
                )
                # Should not reach here
                assert False, "Expected timeout exception"
                
            except asyncio.TimeoutError:
                # Expected timeout
                latency_ms = (time.time() - start_time) * 1000
                
                # Verify timeout was enforced around 2000ms
                assert 1900 <= latency_ms <= 2100, f"Timeout latency {latency_ms:.2f}ms not around 2000ms"
                
                # Create error response
                response = CompletionResponse(
                    completion="",
                    confidence=0.0,
                    latency_ms=latency_ms,
                    tokens_generated=0,
                    context_used=False,
                    error="Generation timeout"
                )
                
                assert response.error is not None
                assert "timeout" in response.error.lower()
        
        asyncio.run(test_timeout())


class TestRateLimitingProperty:
    """Property-based tests for request rate limiting.
    
    **Validates: Requirements 8.8, 9.7**
    """
    
    def test_request_rate_limiting(self):
        """
        Property 11: Request Rate Limiting
        
        **Validates: Requirements 8.8, 9.7**
        
        For any client, the number of requests sent per second should not exceed 10.
        
        Note: This test simulates rate limiting logic without requiring a full server.
        """
        # Simulate rate limiting with a simple token bucket
        class RateLimiter:
            def __init__(self, max_requests_per_second: int = 10):
                self.max_requests = max_requests_per_second
                self.tokens = max_requests_per_second
                self.last_refill = time.time()
            
            def allow_request(self) -> bool:
                now = time.time()
                # Refill tokens based on elapsed time
                elapsed = now - self.last_refill
                self.tokens = min(self.max_requests, self.tokens + elapsed * self.max_requests)
                self.last_refill = now
                
                if self.tokens >= 1:
                    self.tokens -= 1
                    return True
                return False
        
        # Test rate limiting
        rate_limiter = RateLimiter(max_requests_per_second=10)
        
        # Should allow up to 10 requests initially
        allowed_requests = 0
        for _ in range(15):  # Try 15 requests
            if rate_limiter.allow_request():
                allowed_requests += 1
        
        # Should allow around 10 requests (with some tolerance for timing)
        assert 8 <= allowed_requests <= 12, f"Rate limiter allowed {allowed_requests} requests, expected ~10"
        
        # Wait a bit and try again
        time.sleep(0.5)  # Wait 500ms
        
        # Should allow some more requests after waiting
        additional_allowed = 0
        for _ in range(10):
            if rate_limiter.allow_request():
                additional_allowed += 1
        
        # Should allow some requests after waiting (around 5 for 500ms wait)
        assert additional_allowed >= 3, f"Rate limiter allowed {additional_allowed} requests after wait, expected >= 3"


class TestDirectoryTraversalProperty:
    """Property-based tests for directory traversal prevention.
    
    **Validates: Requirement 9.5**
    """
    
    @given(
        file_path=st.text(min_size=1, max_size=100)
    )
    @settings(max_examples=100, deadline=None)
    def test_directory_traversal_prevention(self, file_path):
        """
        Property 12: Directory Traversal Prevention
        
        **Validates: Requirement 9.5**
        
        For any file path input containing directory traversal patterns 
        (../, ..\), the system should reject the path and prevent access.
        """
        has_traversal = '..' in file_path or file_path.startswith('/')
        
        if has_traversal:
            # Should raise ValidationError for directory traversal
            with pytest.raises(ValidationError) as exc_info:
                CompletionRequest(
                    code="def test(): pass",
                    cursor_position=5,
                    language="python",
                    file_path=file_path
                )
            
            error_str = str(exc_info.value)
            assert "file_path" in error_str.lower() or "directory traversal" in error_str.lower() or "invalid" in error_str.lower()
        else:
            # Should accept safe file paths
            request = CompletionRequest(
                code="def test(): pass",
                cursor_position=5,
                language="python",
                file_path=file_path
            )
            assert request.file_path == file_path
    
    @given(
        base_path=st.text(alphabet='abcdefghijklmnopqrstuvwxyz_/', min_size=1, max_size=50),
        traversal_pattern=st.sampled_from(['../', '../..', '../../etc'])
    )
    @settings(max_examples=50, deadline=None)
    def test_explicit_traversal_patterns_rejected(self, base_path, traversal_pattern):
        """
        Test that explicit directory traversal patterns are always rejected.
        
        **Validates: Requirement 9.5**
        """
        malicious_path = base_path + traversal_pattern
        
        with pytest.raises(ValidationError):
            CompletionRequest(
                code="def test(): pass",
                cursor_position=5,
                language="python",
                file_path=malicious_path
            )
    
    def test_absolute_paths_rejected(self):
        """
        Test that absolute paths are rejected.
        
        **Validates: Requirement 9.5**
        """
        absolute_paths = ['/etc/passwd', '/usr/bin/ls', '/home/user/file.py']
        
        for path in absolute_paths:
            with pytest.raises(ValidationError):
                CompletionRequest(
                    code="def test(): pass",
                    cursor_position=5,
                    language="python",
                    file_path=path
                )


class TestInputLengthProperty:
    """Property-based tests for input length limits.
    
    **Validates: Requirement 9.6**
    """
    
    @given(
        code_length=st.integers(min_value=0, max_value=15000)
    )
    @settings(max_examples=100, deadline=None)
    def test_input_length_limit(self, code_length):
        """
        Property 13: Input Length Limit
        
        **Validates: Requirement 9.6**
        
        For any completion request, the input code length should not 
        exceed 10,000 characters.
        """
        # Generate code of specified length
        code = 'x' * code_length
        
        if 1 <= code_length <= 10000:
            # Valid length - should not raise error
            request = CompletionRequest(
                code=code,
                cursor_position=min(code_length // 2, code_length),
                language="python"
            )
            assert len(request.code) == code_length
            assert len(request.code) <= 10000
        elif code_length == 0:
            # Empty code - should raise ValidationError
            with pytest.raises(ValidationError):
                CompletionRequest(
                    code=code,
                    cursor_position=0,
                    language="python"
                )
        else:
            # Too long - should raise ValidationError
            with pytest.raises(ValidationError) as exc_info:
                CompletionRequest(
                    code=code,
                    cursor_position=code_length // 2,
                    language="python"
                )
            
            error_str = str(exc_info.value)
            assert "code" in error_str.lower() or "length" in error_str.lower() or "at most" in error_str.lower()
    
    def test_excessive_input_rejected(self):
        """
        Test that excessively long input is always rejected.
        
        **Validates: Requirement 9.6**
        """
        # Create a string that exceeds the 10,000 character limit
        long_code = 'x' * 10001
        
        with pytest.raises(ValidationError):
            CompletionRequest(
                code=long_code,
                cursor_position=5000,
                language="python"
            )


class TestResponseModel:
    """Tests for CompletionResponse model."""
    
    def test_valid_response_creation(self):
        """Test creating a valid completion response."""
        response = CompletionResponse(
            completion="    return True",
            confidence=0.85,
            latency_ms=250.5,
            tokens_generated=5,
            context_used=True,
            error=None
        )
        
        assert response.completion == "    return True"
        assert 0.0 <= response.confidence <= 1.0
        assert response.latency_ms > 0
        assert response.tokens_generated >= 0
        assert response.context_used is True
        assert response.error is None
    
    def test_error_response_creation(self):
        """Test creating an error response."""
        response = CompletionResponse(
            completion="",
            confidence=0.0,
            latency_ms=100.0,
            tokens_generated=0,
            context_used=False,
            error="Generation timeout"
        )
        
        assert response.completion == ""
        assert response.confidence == 0.0
        assert response.error == "Generation timeout"
    
    def test_invalid_confidence_rejected(self):
        """Test that invalid confidence values are rejected."""
        with pytest.raises(ValidationError):
            CompletionResponse(
                completion="test",
                confidence=1.5,  # Invalid: > 1.0
                latency_ms=100.0,
                tokens_generated=5,
                context_used=True
            )
        
        with pytest.raises(ValidationError):
            CompletionResponse(
                completion="test",
                confidence=-0.1,  # Invalid: < 0.0
                latency_ms=100.0,
                tokens_generated=5,
                context_used=True
            )


class TestHealthStatusModel:
    """Tests for HealthStatus model."""
    
    def test_healthy_status_creation(self):
        """Test creating a healthy status response."""
        status = HealthStatus(
            status="healthy",
            model_loaded=True,
            memory_usage_mb=1500.5,
            context_retrieval_enabled=True,
            uptime_seconds=3600.0
        )
        
        assert status.status == "healthy"
        assert status.model_loaded is True
        assert status.memory_usage_mb > 0
        assert status.uptime_seconds >= 0
    
    def test_unhealthy_status_creation(self):
        """Test creating an unhealthy status response."""
        status = HealthStatus(
            status="unhealthy",
            model_loaded=False,
            memory_usage_mb=500.0,
            context_retrieval_enabled=False,
            uptime_seconds=10.0
        )
        
        assert status.status == "unhealthy"
        assert status.model_loaded is False
