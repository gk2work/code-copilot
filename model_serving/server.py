"""FastAPI server for model serving with async completion endpoints."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any
from collections import defaultdict, deque

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import psutil
import os

from model_serving.data_models import CompletionRequest, CompletionResponse, HealthStatus
from training_module.training import load_quantized_model
from context_retrieval import RepositoryIndex, build_repository_index, retrieve_similar_snippets

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for model and components
model: Optional[PeftModel] = None
tokenizer: Optional[AutoTokenizer] = None
repository_index: Optional[RepositoryIndex] = None
server_start_time: float = 0.0

# Rate limiting storage
client_requests: Dict[str, deque] = defaultdict(lambda: deque())
MAX_REQUESTS_PER_SECOND = 10


def get_memory_usage() -> float:
    """Get current memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def get_client_ip(request: Request) -> str:
    """Extract client IP address from request."""
    # Check for forwarded headers first (for reverse proxies)
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    
    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        return real_ip
    
    # Fall back to direct client IP
    return request.client.host if request.client else "unknown"


def is_rate_limited(client_ip: str) -> bool:
    """Check if client is rate limited.
    
    **Validates: Requirements 8.8, 9.7**
    """
    now = time.time()
    client_queue = client_requests[client_ip]
    
    # Remove requests older than 1 second
    while client_queue and client_queue[0] < now - 1.0:
        client_queue.popleft()
    
    # Check if client has exceeded rate limit
    if len(client_queue) >= MAX_REQUESTS_PER_SECOND:
        return True
    
    # Add current request timestamp
    client_queue.append(now)
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage FastAPI application lifespan - startup and shutdown."""
    global model, tokenizer, repository_index, server_start_time
    
    logger.info("Starting Model Serving Module...")
    server_start_time = time.time()
    
    try:
        # Load quantized model with LoRA adapter
        logger.info("Loading quantized model...")
        memory_before = get_memory_usage()
        logger.info(f"Memory usage before model loading: {memory_before:.2f} MB")
        
        # Load base model with 4-bit quantization
        base_model, tokenizer = load_quantized_model(
            model_name="deepseek-ai/deepseek-coder-1.3b-base",
            device_map="auto",
            trust_remote_code=True
        )
        
        # Check if LoRA adapter exists and load it
        adapter_path = "./checkpoints"
        if os.path.exists(adapter_path) and os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
            logger.info(f"Loading LoRA adapter from {adapter_path}")
            model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            logger.warning(f"No LoRA adapter found at {adapter_path}, using base model")
            model = base_model
        
        # Set model to evaluation mode
        model.eval()
        
        memory_after = get_memory_usage()
        logger.info(f"Memory usage after model loading: {memory_after:.2f} MB")
        logger.info(f"Model loaded successfully. Memory increase: {memory_after - memory_before:.2f} MB")
        
        # Initialize repository index if context retrieval is enabled
        repo_path = os.getenv("REPOSITORY_PATH", ".")
        context_enabled = os.getenv("CONTEXT_RETRIEVAL_ENABLED", "false").lower() == "true"
        
        if context_enabled:
            try:
                logger.info(f"Building repository index from {repo_path}")
                repository_index = build_repository_index(repo_path)
                logger.info(f"Repository index built with {len(repository_index.snippets)} snippets")
            except Exception as e:
                logger.error(f"Failed to build repository index: {e}")
                logger.info("Context retrieval will be disabled")
                repository_index = None
        else:
            logger.info("Context retrieval is disabled")
            repository_index = None
        
        logger.info("Model Serving Module startup complete")
        
    except Exception as e:
        logger.error(f"Failed to initialize Model Serving Module: {e}")
        raise
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down Model Serving Module...")
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    if repository_index is not None:
        del repository_index
    
    # Clear GPU cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    
    logger.info("Model Serving Module shutdown complete")


# Create FastAPI app with lifespan management
app = FastAPI(
    title="DeepSeek Code Completion Assistant",
    description="FastAPI server for AI-powered code completion using DeepSeek-Coder",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for VS Code extension
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_prefix_suffix(code: str, cursor_position: int) -> tuple[str, str]:
    """Extract prefix and suffix from code based on cursor position.
    
    Args:
        code: Complete code string
        cursor_position: 0-indexed cursor position
    
    Returns:
        Tuple of (prefix, suffix)
    
    **Validates: Requirement 4.6**
    """
    if cursor_position < 0 or cursor_position > len(code):
        raise ValueError(f"Cursor position {cursor_position} is out of bounds for code length {len(code)}")
    
    prefix = code[:cursor_position]
    suffix = code[cursor_position:]
    
    return prefix, suffix


def format_fim_prompt(prefix: str, suffix: str, context_snippets: Optional[list[str]] = None) -> str:
    """Format input as FIM prompt with optional context.
    
    Args:
        prefix: Code before cursor
        suffix: Code after cursor
        context_snippets: Optional list of relevant code snippets
    
    Returns:
        Formatted FIM prompt string
    
    **Validates: Requirement 4.8**
    """
    # Add context snippets as comments if provided
    context_str = ""
    if context_snippets:
        context_lines = []
        for i, snippet in enumerate(context_snippets[:3]):  # Limit to top 3
            context_lines.append(f"# Context {i+1}:")
            context_lines.append(f"# {snippet.strip()}")
        context_str = "\n".join(context_lines) + "\n\n"
    
    # Format as FIM prompt
    fim_prompt = f"{context_str}<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>"
    
    return fim_prompt


async def generate_completion(
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.2,
    stop_tokens: list[str] = None
) -> str:
    """Generate code completion using the loaded model.
    
    Args:
        prompt: FIM-formatted prompt
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        stop_tokens: List of stop tokens
    
    Returns:
        Generated completion text
    
    **Validates: Requirements 4.9, 4.10**
    """
    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded")
    
    if stop_tokens is None:
        stop_tokens = ["\n\n", "```", "<fim_middle>", "<fim_suffix>", "<fim_prefix>"]
    
    try:
        # Tokenize input
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        # Move to model device
        inputs = inputs.to(model.device)
        
        # Generate completion
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        
        # Decode only the new tokens (exclude input)
        generated_tokens = outputs[0][inputs.shape[1]:]
        completion = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Apply stop tokens
        for stop_token in stop_tokens:
            if stop_token in completion:
                completion = completion.split(stop_token)[0]
                break
        
        return completion.strip()
        
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return ""


def postprocess_completion(completion: str) -> str:
    """Post-process generated completion to clean up output.
    
    Args:
        completion: Raw generated completion
    
    Returns:
        Cleaned completion text
    
    **Validates: Requirement 4.11**
    """
    if not completion:
        return ""
    
    # Remove incomplete lines (lines that don't end properly)
    lines = completion.split('\n')
    cleaned_lines = []
    
    for i, line in enumerate(lines):
        # Keep complete lines and the last line if it's not empty
        if i == len(lines) - 1:
            # Last line - keep if not empty
            if line.strip():
                cleaned_lines.append(line)
        else:
            # Not last line - always keep
            cleaned_lines.append(line)
    
    # Join lines back
    cleaned = '\n'.join(cleaned_lines)
    
    # Remove any remaining special tokens
    special_tokens = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>", "<|endoftext|>"]
    for token in special_tokens:
        cleaned = cleaned.replace(token, "")
    
    return cleaned.strip()


def compute_confidence(completion: str, prefix: str) -> float:
    """Compute confidence score for completion.
    
    Args:
        completion: Generated completion
        prefix: Code prefix
    
    Returns:
        Confidence score between 0.0 and 1.0
    """
    if not completion:
        return 0.0
    
    # Simple heuristic-based confidence scoring
    confidence = 0.5  # Base confidence
    
    # Boost confidence for longer completions
    if len(completion) > 10:
        confidence += 0.2
    
    # Boost confidence for completions with proper indentation
    if completion.startswith('    ') or completion.startswith('\t'):
        confidence += 0.1
    
    # Boost confidence for completions that look like valid code
    if any(keyword in completion for keyword in ['def ', 'class ', 'if ', 'for ', 'while ', 'return ']):
        confidence += 0.1
    
    # Reduce confidence for very short completions
    if len(completion) < 5:
        confidence -= 0.2
    
    return max(0.0, min(1.0, confidence))


@app.get("/health", response_model=HealthStatus)
async def health_check():
    """Health check endpoint.
    
    Returns server and model status information.
    
    **Validates: Requirements 4.3, 11.9**
    """
    global server_start_time
    
    memory_usage = get_memory_usage()
    uptime = time.time() - server_start_time
    
    # Determine status
    if model is None:
        status = "unhealthy"
        model_loaded = False
    elif memory_usage > 7000:  # 7GB threshold
        status = "degraded"
        model_loaded = True
        logger.warning(f"High memory usage: {memory_usage:.2f} MB")
    else:
        status = "healthy"
        model_loaded = True
    
    return HealthStatus(
        status=status,
        model_loaded=model_loaded,
        memory_usage_mb=memory_usage,
        context_retrieval_enabled=repository_index is not None,
        uptime_seconds=uptime
    )


@app.post("/completions", response_model=CompletionResponse)
async def complete_code(request: CompletionRequest, http_request: Request):
    """Generate code completion for the given request.
    
    **Validates: Requirements 4.2, 4.7, 4.12**
    """
    start_time = time.time()
    
    try:
        # Check rate limiting
        client_ip = get_client_ip(http_request)
        if is_rate_limited(client_ip):
            logger.warning(f"Rate limit exceeded for client {client_ip}")
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Maximum 10 requests per second allowed."
            )
        
        # Validate model is loaded
        if model is None or tokenizer is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Please check server health."
            )
        
        # Extract prefix and suffix
        prefix, suffix = extract_prefix_suffix(request.code, request.cursor_position)
        
        # Retrieve context snippets if enabled
        context_snippets = []
        context_used = False
        
        if repository_index is not None:
            try:
                similar_snippets = retrieve_similar_snippets(
                    query=prefix,
                    index=repository_index,
                    top_k=3,
                    min_similarity=0.3
                )
                context_snippets = [snippet.content for snippet in similar_snippets]
                context_used = len(context_snippets) > 0
                
                if context_used:
                    logger.info(f"Retrieved {len(context_snippets)} context snippets")
                
            except Exception as e:
                logger.warning(f"Context retrieval failed: {e}")
                context_used = False
                # Continue with completion request without context (degraded mode)
        
        # Format FIM prompt
        prompt = format_fim_prompt(prefix, suffix, context_snippets)
        
        # Generate completion with timeout
        try:
            raw_completion = await asyncio.wait_for(
                generate_completion(
                    prompt=prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature
                ),
                timeout=2.0  # 2 second timeout
            )
        except asyncio.TimeoutError:
            logger.warning("Generation timeout exceeded")
            return CompletionResponse(
                completion="",
                confidence=0.0,
                latency_ms=(time.time() - start_time) * 1000,
                tokens_generated=0,
                context_used=context_used,
                error="Generation timeout"
            )
        
        # Post-process completion
        completion = postprocess_completion(raw_completion)
        
        # Compute confidence score
        confidence = compute_confidence(completion, prefix)
        
        # Calculate metrics
        latency_ms = (time.time() - start_time) * 1000
        tokens_generated = len(tokenizer.encode(completion)) if completion else 0
        
        # Log metrics and monitoring
        memory_usage = get_memory_usage()
        logger.info(
            f"Completion generated: {tokens_generated} tokens, "
            f"{latency_ms:.2f}ms latency, "
            f"confidence: {confidence:.2f}, "
            f"context_used: {context_used}, "
            f"memory: {memory_usage:.2f}MB"
        )
        
        # Log warning if memory usage is high
        if memory_usage > 6000:  # 6GB threshold
            logger.warning(f"High memory usage detected: {memory_usage:.2f} MB")
        
        # Log alert if latency is high
        if latency_ms > 1000:  # P95 threshold
            logger.warning(f"High latency detected: {latency_ms:.2f}ms")
        
        return CompletionResponse(
            completion=completion,
            confidence=confidence,
            latency_ms=latency_ms,
            tokens_generated=tokens_generated,
            context_used=context_used,
            error=None
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Handle unexpected errors
        latency_ms = (time.time() - start_time) * 1000
        error_msg = f"Generation failed: {str(e)}"
        
        logger.error(error_msg)
        
        return CompletionResponse(
            completion="",
            confidence=0.0,
            latency_ms=latency_ms,
            tokens_generated=0,
            context_used=False,
            error=error_msg
        )


if __name__ == "__main__":
    import uvicorn
    
    # Run server
    uvicorn.run(
        "model_serving.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )