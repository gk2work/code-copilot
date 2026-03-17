#!/usr/bin/env python3
"""Start the Model Serving Module server.

This script starts the FastAPI server for code completion inference.
"""

import os
import sys
import argparse
import uvicorn
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Start DeepSeek Code Completion Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--adapter-path", default="./checkpoints", help="Path to LoRA adapter weights")
    parser.add_argument("--repo-path", default=".", help="Repository path for context retrieval")
    parser.add_argument("--enable-context", action="store_true", help="Enable context retrieval")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    
    args = parser.parse_args()
    
    # Set environment variables for server configuration
    os.environ["REPOSITORY_PATH"] = args.repo_path
    os.environ["CONTEXT_RETRIEVAL_ENABLED"] = "true" if args.enable_context else "false"
    
    # Check if adapter exists
    adapter_path = Path(args.adapter_path)
    if adapter_path.exists() and (adapter_path / "adapter_config.json").exists():
        print(f"✅ Found LoRA adapter at {adapter_path}")
    else:
        print(f"⚠️  No LoRA adapter found at {adapter_path}")
        print("   Server will use base model without fine-tuning")
    
    # Check repository path for context retrieval
    if args.enable_context:
        repo_path = Path(args.repo_path)
        if repo_path.exists() and repo_path.is_dir():
            print(f"✅ Repository path for context retrieval: {repo_path}")
        else:
            print(f"❌ Invalid repository path: {repo_path}")
            sys.exit(1)
    else:
        print("ℹ️  Context retrieval is disabled")
    
    print(f"\n🚀 Starting DeepSeek Code Completion Server...")
    print(f"   Host: {args.host}")
    print(f"   Port: {args.port}")
    print(f"   Log level: {args.log_level}")
    print(f"   Reload: {args.reload}")
    print(f"\n📡 Server will be available at: http://{args.host}:{args.port}")
    print(f"📊 Health check: http://{args.host}:{args.port}/health")
    print(f"📝 API docs: http://{args.host}:{args.port}/docs")
    print(f"\n⏳ Loading model... (this may take a few minutes)")
    
    # Start the server
    uvicorn.run(
        "model_serving.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        access_log=True
    )

if __name__ == "__main__":
    main()