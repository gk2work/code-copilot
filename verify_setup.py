#!/usr/bin/env python3
"""
Verification script to check if all dependencies are installed correctly.
"""

import sys
import importlib

def check_import(module_name, package_name=None):
    """Check if a module can be imported."""
    try:
        importlib.import_module(module_name)
        print(f"✅ {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"❌ {package_name or module_name}: {e}")
        return False

def main():
    print("🔍 Verifying DeepSeek Code Completion Assistant setup...\n")
    
    print("Core ML Dependencies:")
    results = []
    results.append(check_import("torch", "PyTorch"))
    results.append(check_import("transformers", "Transformers"))
    results.append(check_import("peft", "PEFT"))
    results.append(check_import("bitsandbytes", "BitsAndBytes"))
    
    print("\nAPI Serving:")
    results.append(check_import("fastapi", "FastAPI"))
    results.append(check_import("uvicorn", "Uvicorn"))
    results.append(check_import("pydantic", "Pydantic"))
    
    print("\nData Processing:")
    results.append(check_import("sklearn", "scikit-learn"))
    results.append(check_import("datasets", "Datasets"))
    
    print("\nTesting:")
    results.append(check_import("hypothesis", "Hypothesis"))
    results.append(check_import("pytest", "Pytest"))
    
    print("\nUtilities:")
    results.append(check_import("numpy", "NumPy"))
    results.append(check_import("scipy", "SciPy"))
    results.append(check_import("tree_sitter", "Tree-sitter"))
    
    print("\n" + "="*50)
    if all(results):
        print("✅ All dependencies are installed correctly!")
        return 0
    else:
        print("❌ Some dependencies are missing. Please run setup.sh")
        return 1

if __name__ == "__main__":
    sys.exit(main())
