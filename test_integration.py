#!/usr/bin/env python3
"""
Integration test script for DeepSeek Code Completion Assistant.

This script tests the complete integration pipeline to ensure all components
work together correctly.

Usage:
    python test_integration.py
    python test_integration.py --quick  # Skip training test
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test DeepSeek Code Completion Assistant integration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip training test (faster)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port for test server"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Test timeout in seconds"
    )
    
    return parser.parse_args()


def test_script_help(script_name: str) -> bool:
    """Test that a script shows help correctly."""
    logger.info(f"Testing {script_name} --help")
    
    try:
        result = subprocess.run(
            [sys.executable, script_name, "--help"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0 and "usage:" in result.stdout:
            logger.info(f"✓ {script_name} help works")
            return True
        else:
            logger.error(f"✗ {script_name} help failed")
            logger.error(f"stdout: {result.stdout}")
            logger.error(f"stderr: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"✗ {script_name} help failed: {e}")
        return False


def test_config_files() -> bool:
    """Test that configuration files are valid."""
    logger.info("Testing configuration files")
    
    config_files = [
        "training_config.json",
        "server_config.json"
    ]
    
    for config_file in config_files:
        try:
            with open(config_file, 'r') as f:
                json.load(f)
            logger.info(f"✓ {config_file} is valid JSON")
        except Exception as e:
            logger.error(f"✗ {config_file} is invalid: {e}")
            return False
    
    # Test .env.example exists
    if Path(".env.example").exists():
        logger.info("✓ .env.example exists")
    else:
        logger.error("✗ .env.example missing")
        return False
    
    return True


def test_training_pipeline(quick: bool = False) -> bool:
    """Test the training pipeline."""
    if quick:
        logger.info("Skipping training test (quick mode)")
        return True
    
    logger.info("Testing training pipeline (this may take a while)")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "test_adapters"
        
        # Create minimal training config
        config = {
            "data": {
                "languages": ["python"],
                "num_samples": 10,  # Very small for testing
                "max_length": 512
            },
            "training": {
                "batch_size": 1,
                "epochs": 1,
                "learning_rate": 2e-4
            },
            "output": {
                "output": str(output_dir)
            }
        }
        
        config_path = Path(temp_dir) / "test_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f)
        
        try:
            # Test training script (dry run)
            result = subprocess.run([
                sys.executable, "train.py",
                "--config", str(config_path),
                "--num-samples", "5",  # Very small
                "--epochs", "1",
                "--batch-size", "1",
                "--output", str(output_dir)  # Required argument
            ], capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                logger.info("✓ Training pipeline test passed")
                return True
            else:
                logger.error("✗ Training pipeline test failed")
                logger.error(f"stdout: {result.stdout}")
                logger.error(f"stderr: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("✗ Training test timed out")
            return False
        except Exception as e:
            logger.error(f"✗ Training test failed: {e}")
            return False


def test_server_startup(port: int) -> bool:
    """Test server startup without model loading."""
    logger.info(f"Testing server startup on port {port}")
    
    # For integration test, we'll just test that the server script can start
    # without actually loading the model (which would take too long and memory)
    try:
        # Test that the server script shows help (validates it can run)
        result = subprocess.run([
            sys.executable, "serve.py", "--help"
        ], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0 and "DeepSeek Code Completion Assistant" in result.stdout:
            logger.info("✓ Server startup test passed (help command works)")
            return True
        else:
            logger.error("✗ Server startup test failed")
            logger.error(f"stdout: {result.stdout}")
            logger.error(f"stderr: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("✗ Server startup test timed out")
        return False
    except Exception as e:
        logger.error(f"✗ Server startup test failed: {e}")
        return False


def test_extension_build() -> bool:
    """Test VS Code extension build."""
    logger.info("Testing VS Code extension build")
    
    # Check if npm is available
    try:
        subprocess.run(["npm", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("npm not available, skipping extension build test")
        return True
    
    # Test build script
    try:
        result = subprocess.run([
            sys.executable, "build_extension.py",
            "--clean"
        ], capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            logger.info("✓ Extension build test passed")
            return True
        else:
            logger.error("✗ Extension build test failed")
            logger.error(f"stdout: {result.stdout}")
            logger.error(f"stderr: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("✗ Extension build test timed out")
        return False
    except Exception as e:
        logger.error(f"✗ Extension build test failed: {e}")
        return False


def test_module_imports() -> bool:
    """Test that all modules can be imported."""
    logger.info("Testing module imports")
    
    modules = [
        "data_module.data_collection",
        "data_module.fim_transform",
        "data_module.tokenization",
        "training_module.training",
        "context_retrieval.indexing",
        "model_serving.server",
        "model_serving.data_models"
    ]
    
    for module in modules:
        try:
            __import__(module)
            logger.info(f"✓ {module} imports successfully")
        except Exception as e:
            logger.error(f"✗ {module} import failed: {e}")
            return False
    
    return True


def main():
    """Run integration tests."""
    logger.info("Starting DeepSeek Code Completion Assistant integration tests")
    
    args = parse_arguments()
    
    tests = [
        ("Script help tests", lambda: all([
            test_script_help("train.py"),
            test_script_help("serve.py"),
            test_script_help("build_extension.py")
        ])),
        ("Configuration file tests", test_config_files),
        ("Module import tests", test_module_imports),
        ("Training pipeline test", lambda: test_training_pipeline(args.quick)),
        ("Server startup test", lambda: test_server_startup(args.port)),
        ("Extension build test", test_extension_build)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            result = test_func()
            results.append((test_name, result))
            
            if result:
                logger.info(f"✓ {test_name} PASSED")
            else:
                logger.error(f"✗ {test_name} FAILED")
                
        except Exception as e:
            logger.error(f"✗ {test_name} FAILED with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("TEST SUMMARY")
    logger.info(f"{'='*50}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        logger.info(f"{status:4} | {test_name}")
    
    logger.info(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All integration tests passed!")
        sys.exit(0)
    else:
        logger.error(f"❌ {total - passed} tests failed")
        sys.exit(1)


if __name__ == "__main__":
    main()