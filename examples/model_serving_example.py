#!/usr/bin/env python3
"""Example usage of the Model Serving Module.

This example demonstrates how to:
1. Start the FastAPI server
2. Make completion requests
3. Handle responses and errors

Note: This example requires the model to be trained first.
Run the training module example before using this.
"""

import asyncio
import json
import time
from typing import Dict, Any

import httpx
from model_serving.data_models import CompletionRequest, CompletionResponse


async def test_completion_request(client: httpx.AsyncClient, code: str, cursor_pos: int, language: str = "python") -> Dict[str, Any]:
    """Test a completion request."""
    request_data = {
        "code": code,
        "cursor_position": cursor_pos,
        "language": language,
        "max_tokens": 64,
        "temperature": 0.2
    }
    
    print(f"\n📝 Testing completion for:")
    print(f"Code: {repr(code)}")
    print(f"Cursor position: {cursor_pos}")
    print(f"Language: {language}")
    
    try:
        start_time = time.time()
        response = await client.post("/completions", json=request_data, timeout=5.0)
        latency = (time.time() - start_time) * 1000
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Success! Latency: {latency:.2f}ms")
            print(f"Completion: {repr(data['completion'])}")
            print(f"Confidence: {data['confidence']:.2f}")
            print(f"Tokens generated: {data['tokens_generated']}")
            print(f"Context used: {data['context_used']}")
            return data
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            return {"error": f"HTTP {response.status_code}"}
            
    except Exception as e:
        print(f"❌ Request failed: {e}")
        return {"error": str(e)}


async def test_health_check(client: httpx.AsyncClient) -> Dict[str, Any]:
    """Test the health check endpoint."""
    print("\n🏥 Testing health check...")
    
    try:
        response = await client.get("/health", timeout=5.0)
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Server status: {data['status']}")
            print(f"Model loaded: {data['model_loaded']}")
            print(f"Memory usage: {data['memory_usage_mb']:.2f} MB")
            print(f"Context retrieval: {data['context_retrieval_enabled']}")
            print(f"Uptime: {data['uptime_seconds']:.2f} seconds")
            return data
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return {"error": f"HTTP {response.status_code}"}
            
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return {"error": str(e)}


async def test_rate_limiting(client: httpx.AsyncClient):
    """Test rate limiting by sending many requests quickly."""
    print("\n🚦 Testing rate limiting (sending 15 requests quickly)...")
    
    request_data = {
        "code": "def test():",
        "cursor_position": 11,
        "language": "python",
        "max_tokens": 32,
        "temperature": 0.2
    }
    
    successful_requests = 0
    rate_limited_requests = 0
    
    # Send 15 requests as quickly as possible
    tasks = []
    for i in range(15):
        task = client.post("/completions", json=request_data, timeout=5.0)
        tasks.append(task)
    
    responses = await asyncio.gather(*tasks, return_exceptions=True)
    
    for i, response in enumerate(responses):
        if isinstance(response, Exception):
            print(f"Request {i+1}: Exception - {response}")
        elif response.status_code == 200:
            successful_requests += 1
        elif response.status_code == 429:
            rate_limited_requests += 1
        else:
            print(f"Request {i+1}: HTTP {response.status_code}")
    
    print(f"✅ Successful requests: {successful_requests}")
    print(f"🚫 Rate limited requests: {rate_limited_requests}")
    print(f"📊 Rate limiting is {'working' if rate_limited_requests > 0 else 'not active'}")


async def test_invalid_requests(client: httpx.AsyncClient):
    """Test various invalid request scenarios."""
    print("\n❌ Testing invalid request handling...")
    
    test_cases = [
        {
            "name": "Empty code",
            "data": {"code": "", "cursor_position": 0, "language": "python"}
        },
        {
            "name": "Invalid cursor position",
            "data": {"code": "def test():", "cursor_position": 100, "language": "python"}
        },
        {
            "name": "Unsupported language",
            "data": {"code": "def test():", "cursor_position": 5, "language": "cobol"}
        },
        {
            "name": "Invalid temperature",
            "data": {"code": "def test():", "cursor_position": 5, "language": "python", "temperature": 2.0}
        },
        {
            "name": "Invalid max_tokens",
            "data": {"code": "def test():", "cursor_position": 5, "language": "python", "max_tokens": 1000}
        },
        {
            "name": "Directory traversal in file_path",
            "data": {"code": "def test():", "cursor_position": 5, "language": "python", "file_path": "../../../etc/passwd"}
        }
    ]
    
    for test_case in test_cases:
        try:
            response = await client.post("/completions", json=test_case["data"], timeout=5.0)
            if response.status_code == 400:
                print(f"✅ {test_case['name']}: Correctly rejected (HTTP 400)")
            else:
                print(f"⚠️  {test_case['name']}: Unexpected status {response.status_code}")
        except Exception as e:
            print(f"❌ {test_case['name']}: Exception - {e}")


async def main():
    """Main example function."""
    print("🚀 Model Serving Module Example")
    print("=" * 50)
    
    # Server URL (adjust if running on different host/port)
    server_url = "http://localhost:8000"
    
    print(f"Connecting to server at {server_url}")
    print("Note: Make sure the server is running with: python -m model_serving.server")
    
    async with httpx.AsyncClient(base_url=server_url) as client:
        # Test health check
        health_data = await test_health_check(client)
        
        if health_data.get("model_loaded"):
            print("\n🎯 Model is loaded, testing completions...")
            
            # Test various completion scenarios
            test_cases = [
                ("def calculate_sum(a, b):", 23, "python"),
                ("function fibonacci(n) {", 21, "javascript"),
                ("class Calculator {", 17, "typescript"),
                ("public static void main(", 23, "java"),
                ("for i in range(10):", 18, "python"),
            ]
            
            for code, cursor_pos, language in test_cases:
                await test_completion_request(client, code, cursor_pos, language)
                await asyncio.sleep(0.1)  # Small delay between requests
            
            # Test rate limiting
            await test_rate_limiting(client)
            
        else:
            print("\n⚠️  Model is not loaded. Server is running but cannot generate completions.")
            print("This is expected if you haven't trained a model yet.")
        
        # Test invalid requests (works regardless of model status)
        await test_invalid_requests(client)
    
    print("\n✅ Example completed!")
    print("\nNext steps:")
    print("1. Train a model using the training module")
    print("2. Start the server with model loading enabled")
    print("3. Try the VS Code extension for real-time completions")


if __name__ == "__main__":
    asyncio.run(main())