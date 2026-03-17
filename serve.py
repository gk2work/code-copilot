#!/usr/bin/env python3
"""
Main server script for DeepSeek Code Completion Assistant.

This script wires together model loading, context retrieval, and FastAPI server
to provide a complete inference service.

Usage:
    python serve.py --model-path ./adapters --port 8000
    python serve.py --config server_config.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

# Import our modules
from model_serving.server import app, lifespan
from model_serving.data_models import CompletionRequest, CompletionResponse
from context_retrieval.indexing import build_repository_index, RepositoryIndex

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('server.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Serve DeepSeek Code Completion Assistant",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration file
    parser.add_argument(
        "--config", 
        type=str,
        help="Path to server configuration JSON file"
    )
    
    # Model arguments
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to trained adapter directory"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="deepseek-ai/deepseek-coder-1.3b-base",
        help="Base model name from HuggingFace"
    )
    
    # Server arguments
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind server to"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind server to"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes"
    )
    
    # Context retrieval arguments
    parser.add_argument(
        "--enable-context",
        action="store_true",
        help="Enable repository context retrieval"
    )
    parser.add_argument(
        "--repo-path",
        type=str,
        default=".",
        help="Path to repository for context indexing"
    )
    parser.add_argument(
        "--context-snippets",
        type=int,
        default=3,
        help="Number of context snippets to retrieve"
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.3,
        help="Minimum similarity threshold for context retrieval"
    )
    
    # Generation arguments
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Request timeout in seconds"
    )
    
    # System arguments
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    parser.add_argument(
        "--memory-limit",
        type=float,
        default=7.0,
        help="Memory limit in GB"
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in configuration file: {e}")
        sys.exit(1)


def merge_config(args: argparse.Namespace, config: Optional[Dict] = None) -> Dict:
    """Merge command line arguments with configuration file."""
    # Start with command line arguments
    merged = vars(args).copy()
    
    # Override with config file if provided
    if config:
        for key, value in config.items():
            if key in merged:
                merged[key] = value
            else:
                logger.warning(f"Unknown config key: {key}")
    
    return merged


def validate_config(config: Dict) -> None:
    """Validate server configuration."""
    # Check model path
    if config.get('model_path'):
        model_path = Path(config['model_path'])
        if not model_path.exists():
            logger.error(f"Model path does not exist: {model_path}")
            sys.exit(1)
        
        # Check for adapter files
        adapter_files = list(model_path.glob("adapter_*.bin"))
        if not adapter_files:
            logger.warning(f"No adapter files found in {model_path}")
    
    # Check repository path for context retrieval
    if config['enable_context']:
        repo_path = Path(config['repo_path'])
        if not repo_path.exists():
            logger.error(f"Repository path does not exist: {repo_path}")
            sys.exit(1)
    
    # Check port availability
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex((config['host'], config['port']))
    sock.close()
    
    if result == 0:
        logger.warning(f"Port {config['port']} is already in use")
    
    logger.info("Configuration validation passed")


def setup_context_retrieval(config: Dict) -> Optional[RepositoryIndex]:
    """Setup repository context retrieval if enabled."""
    if not config['enable_context']:
        logger.info("Context retrieval disabled")
        return None
    
    logger.info(f"Building repository index from {config['repo_path']}")
    try:
        index = build_repository_index(
            repo_path=config['repo_path'],
            max_features=5000
        )
        logger.info(f"Built index with {len(index.snippets)} code snippets")
        return index
    except Exception as e:
        logger.error(f"Failed to build repository index: {e}")
        logger.info("Continuing without context retrieval")
        return None


def create_app(config: Dict, repository_index: Optional[RepositoryIndex] = None) -> FastAPI:
    """Create FastAPI application with configuration."""
    # Set global configuration for the server module
    os.environ['MODEL_PATH'] = config.get('model_path', '')
    os.environ['BASE_MODEL'] = config['base_model']
    os.environ['MAX_TOKENS'] = str(config['max_tokens'])
    os.environ['TEMPERATURE'] = str(config['temperature'])
    os.environ['TIMEOUT'] = str(config['timeout'])
    os.environ['DEVICE'] = config['device']
    os.environ['MEMORY_LIMIT'] = str(config['memory_limit'])
    
    if repository_index:
        os.environ['ENABLE_CONTEXT'] = 'true'
        os.environ['CONTEXT_SNIPPETS'] = str(config['context_snippets'])
        os.environ['MIN_SIMILARITY'] = str(config['min_similarity'])
        # Store index in app state (will be accessed by server module)
        app.state.repository_index = repository_index
    else:
        os.environ['ENABLE_CONTEXT'] = 'false'
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify allowed origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


def main():
    """Main server startup."""
    logger.info("Starting DeepSeek Code Completion Assistant server")
    
    # Parse arguments
    args = parse_arguments()
    
    # Load configuration file if provided
    config_data = None
    if args.config:
        config_data = load_config(args.config)
    
    # Merge configuration
    config = merge_config(args, config_data)
    
    # Validate configuration
    validate_config(config)
    
    # Log configuration
    logger.info("Server configuration:")
    for key, value in config.items():
        if 'path' in key.lower():
            logger.info(f"  {key}: {value}")
        else:
            logger.info(f"  {key}: {value}")
    
    try:
        # Setup context retrieval
        repository_index = setup_context_retrieval(config)
        
        # Create FastAPI app
        fastapi_app = create_app(config, repository_index)
        
        # Start server
        logger.info(f"Starting server on {config['host']}:{config['port']}")
        logger.info("Server endpoints:")
        logger.info("  POST /completions - Generate code completions")
        logger.info("  GET /health - Health check")
        logger.info("  GET /docs - API documentation")
        
        uvicorn.run(
            fastapi_app,
            host=config['host'],
            port=config['port'],
            workers=config['workers'],
            log_level="info",
            access_log=True,
            lifespan="on"
        )
        
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Server startup failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()