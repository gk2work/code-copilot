"""Data models for Model Serving Module using Pydantic."""

from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


class CompletionRequest(BaseModel):
    """Request model for code completion endpoint.
    
    Validates all input parameters according to requirements.
    """
    
    code: str = Field(
        ...,
        description="Code prefix before cursor",
        min_length=1,
        max_length=10000
    )
    cursor_position: int = Field(
        ...,
        ge=0,
        description="Cursor position in code (0-indexed)"
    )
    language: str = Field(
        ...,
        description="Programming language"
    )
    file_path: Optional[str] = Field(
        None,
        description="Current file path"
    )
    context_snippets: Optional[List[str]] = Field(
        None,
        description="Additional context snippets"
    )
    max_tokens: int = Field(
        128,
        ge=1,
        le=512,
        description="Maximum tokens to generate"
    )
    temperature: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description="Sampling temperature"
    )
    
    @field_validator('cursor_position')
    @classmethod
    def validate_cursor_position(cls, v, info):
        """Validate cursor position is within code length.
        
        **Validates: Requirement 12.6**
        """
        # Note: We can't validate against code length here because
        # code is not yet available in the validator context.
        # This validation will be done in the endpoint handler.
        return v
    
    @field_validator('language')
    @classmethod
    def validate_language(cls, v):
        """Validate language is supported."""
        supported_languages = ["python", "typescript", "javascript", "java", "cpp"]
        if v not in supported_languages:
            raise ValueError(
                f"Unsupported language: {v}. "
                f"Supported languages: {', '.join(supported_languages)}"
            )
        return v
    
    @field_validator('file_path')
    @classmethod
    def validate_file_path(cls, v):
        """Validate file path for directory traversal attacks.
        
        **Validates: Requirement 9.5**
        """
        if v is None:
            return v
        
        # Check for directory traversal patterns
        if '..' in v or v.startswith('/'):
            raise ValueError(
                "Invalid file path: directory traversal patterns not allowed"
            )
        
        return v
    
    def model_post_init(self, __context):
        """Additional validation after model initialization."""
        # Validate cursor position is within code length
        if self.cursor_position > len(self.code):
            raise ValueError(
                f"Cursor position {self.cursor_position} exceeds code length {len(self.code)}"
            )


class CompletionResponse(BaseModel):
    """Response model for code completion endpoint."""
    
    completion: str = Field(
        ...,
        description="Generated code completion"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for completion"
    )
    latency_ms: float = Field(
        ...,
        gt=0.0,
        description="Request processing latency in milliseconds"
    )
    tokens_generated: int = Field(
        ...,
        ge=0,
        description="Number of tokens generated"
    )
    context_used: bool = Field(
        ...,
        description="Whether repository context was used"
    )
    error: Optional[str] = Field(
        None,
        description="Error message if generation failed"
    )


class HealthStatus(BaseModel):
    """Health check response model."""
    
    status: str = Field(
        ...,
        description="Server status (healthy, unhealthy, degraded)"
    )
    model_loaded: bool = Field(
        ...,
        description="Whether model is loaded and ready"
    )
    memory_usage_mb: float = Field(
        ...,
        ge=0.0,
        description="Current memory usage in megabytes"
    )
    context_retrieval_enabled: bool = Field(
        ...,
        description="Whether context retrieval is enabled"
    )
    uptime_seconds: float = Field(
        ...,
        ge=0.0,
        description="Server uptime in seconds"
    )
