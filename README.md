# DeepSeek Code Completion Assistant

A locally-running, AI-powered code completion system optimized for MacBook Pro with 8GB RAM. Fine-tunes DeepSeek-Coder-1.3B using memory-efficient techniques (4-bit quantization, LoRA) and provides real-time code completions through a VS Code extension.

## Features

- **Privacy-First**: All processing happens locally, no code leaves your machine
- **Memory-Efficient**: Operates within 8GB RAM using 4-bit quantization and LoRA
- **Repository-Aware**: Context retrieval provides relevant cross-file completions
- **Fast**: Sub-second completion latency with optimized inference
- **Multi-Language**: Supports Python, TypeScript, JavaScript, Java, and C++

## Project Structure

```
.
├── data_module/          # Training data collection and processing
├── training_module/      # Model fine-tuning with memory optimizations
├── context_retrieval/    # Repository indexing and similarity search
├── model_serving/        # FastAPI inference server
├── ide_extension/        # VS Code extension
└── tests/               # Test suite
```

## Setup

### Quick Setup (Recommended)

Run the automated setup script:

```bash
./setup.sh
```

This will:

- Create a Python virtual environment
- Install all Python dependencies
- Install VS Code extension dependencies

### Manual Setup

#### Python Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

#### VS Code Extension

```bash
cd ide_extension
npm install
npm run compile
```

### Verify Installation

```bash
./venv/bin/python verify_setup.py
```

This will check that all dependencies are installed correctly.

## Usage

### Training

Training scripts will be implemented in later tasks.

### Running the Server

Server implementation will be completed in later tasks.

### Installing the Extension

Extension installation instructions will be provided after implementation.

## Requirements

- Python 3.9+
- Node.js 18+
- 8GB RAM minimum
- macOS (optimized for Apple Silicon)

## License

MIT
