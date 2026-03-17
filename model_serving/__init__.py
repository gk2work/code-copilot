"""Model Serving Module for FastAPI inference server."""

from model_serving.data_models import CompletionRequest, CompletionResponse, HealthStatus
from model_serving.server import (
    app,
    extract_prefix_suffix,
    format_fim_prompt,
    generate_completion,
    postprocess_completion,
    compute_confidence,
    get_memory_usage,
    is_rate_limited
)

__all__ = [
    'CompletionRequest',
    'CompletionResponse', 
    'HealthStatus',
    'app',
    'extract_prefix_suffix',
    'format_fim_prompt',
    'generate_completion',
    'postprocess_completion',
    'compute_confidence',
    'get_memory_usage',
    'is_rate_limited'
]
