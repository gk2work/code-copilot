#!/bin/bash

# Setup script for DeepSeek Code Completion Assistant

set -e

echo "🚀 Setting up DeepSeek Code Completion Assistant..."

# Check Python version
echo "📋 Checking Python version..."
python3 --version

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "🐍 Creating Python virtual environment..."
    python3 -m venv venv
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment and install dependencies
echo "📦 Installing Python dependencies..."
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# Install VS Code extension dependencies
echo "📦 Installing VS Code extension dependencies..."
cd ide_extension
npm install
cd ..

echo "✅ Setup complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To compile the VS Code extension, run:"
echo "  cd ide_extension && npm run compile"
