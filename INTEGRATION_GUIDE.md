# Integration Guide

This guide explains how to use the complete DeepSeek Code Completion Assistant system with the integrated scripts and configuration files.

## Quick Start

### 1. Training a Model

```bash
# Basic training with default settings
python train.py --output ./my-adapters --epochs 3

# Training with custom configuration
python train.py --config training_config.json --output ./my-adapters

# Training with specific languages and parameters
python train.py \
  --languages python typescript \
  --num-samples 5000 \
  --batch-size 2 \
  --epochs 5 \
  --output ./my-adapters
```

### 2. Starting the Server

```bash
# Basic server startup
python serve.py --model-path ./my-adapters --port 8000

# Server with configuration file
python serve.py --config server_config.json

# Server with context retrieval enabled
python serve.py \
  --model-path ./my-adapters \
  --enable-context \
  --repo-path ./my-project \
  --port 8000
```

### 3. Building the VS Code Extension

```bash
# Build extension for production
python build_extension.py --package

# Development build with watch mode
python build_extension.py --dev

# Clean build
python build_extension.py --clean --package
```

## Complete Workflow

### Step 1: Environment Setup

1. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   cd ide_extension && npm install
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your settings
   ```

### Step 2: Train the Model

1. **Prepare training configuration**:

   ```json
   {
     "data": {
       "languages": ["python", "typescript"],
       "num_samples": 10000
     },
     "training": {
       "batch_size": 4,
       "epochs": 3
     },
     "output": {
       "output": "./adapters"
     }
   }
   ```

2. **Start training**:

   ```bash
   python train.py --config training_config.json
   ```

3. **Monitor training**:
   ```bash
   tail -f training.log
   ```

### Step 3: Start the Server

1. **Configure server**:

   ```json
   {
     "model": {
       "model_path": "./adapters"
     },
     "server": {
       "port": 8000
     },
     "context_retrieval": {
       "enable_context": true,
       "repo_path": "./my-project"
     }
   }
   ```

2. **Start server**:

   ```bash
   python serve.py --config server_config.json
   ```

3. **Test server**:
   ```bash
   curl http://localhost:8000/health
   ```

### Step 4: Install VS Code Extension

1. **Build extension**:

   ```bash
   python build_extension.py --package
   ```

2. **Install in VS Code**:
   - Open VS Code
   - Go to Extensions (Ctrl+Shift+X)
   - Click "..." menu → "Install from VSIX..."
   - Select `ide_extension/*.vsix`

3. **Configure extension**:
   - Open VS Code settings
   - Search for "deepseek"
   - Set server URL to `http://localhost:8000`

### Step 5: Test End-to-End

1. **Open a Python file in VS Code**
2. **Start typing code**
3. **Wait for inline completion suggestions**
4. **Press Tab to accept or Escape to reject**

## Configuration Options

### Training Configuration

| Option            | Description                | Default                                  |
| ----------------- | -------------------------- | ---------------------------------------- |
| `--languages`     | Programming languages      | `["python", "typescript", "javascript"]` |
| `--num-samples`   | Number of training samples | `10000`                                  |
| `--batch-size`    | Training batch size        | `4`                                      |
| `--epochs`        | Number of training epochs  | `3`                                      |
| `--learning-rate` | Learning rate              | `2e-4`                                   |
| `--output`        | Output directory           | Required                                 |

### Server Configuration

| Option             | Description                 | Default  |
| ------------------ | --------------------------- | -------- |
| `--model-path`     | Path to trained adapter     | Required |
| `--port`           | Server port                 | `8000`   |
| `--enable-context` | Enable context retrieval    | `false`  |
| `--repo-path`      | Repository path for context | `.`      |
| `--max-tokens`     | Maximum tokens to generate  | `128`    |
| `--temperature`    | Sampling temperature        | `0.2`    |

### Extension Configuration

| Setting                     | Description          | Default                                                 |
| --------------------------- | -------------------- | ------------------------------------------------------- |
| `deepseek.serverUrl`        | Server URL           | `http://localhost:8000`                                 |
| `deepseek.timeout`          | Request timeout (ms) | `3000`                                                  |
| `deepseek.enabledLanguages` | Enabled languages    | `["python", "typescript", "javascript", "java", "cpp"]` |
| `deepseek.debounceDelay`    | Debounce delay (ms)  | `300`                                                   |

## Advanced Usage

### Custom Training Data

```python
# train.py with custom data source
from data_module.data_collection import collect_data

# Collect data from specific repositories
dataset = collect_data(
    sources=["my-org/repo1", "my-org/repo2"],
    languages=["python"],
    num_samples=5000
)
```

### Custom Context Retrieval

```python
# serve.py with custom indexing
from context_retrieval.indexing import build_repository_index

# Build index with custom settings
index = build_repository_index(
    repo_path="./my-project",
    max_features=10000,
    ngram_range=(1, 3)
)
```

### Extension Customization

```typescript
// Custom completion provider
class CustomCompletionProvider implements vscode.InlineCompletionItemProvider {
  async provideInlineCompletionItems(
    document: vscode.TextDocument,
    position: vscode.Position,
  ): Promise<vscode.InlineCompletionItem[]> {
    // Custom logic here
  }
}
```

## Monitoring and Debugging

### Training Monitoring

```bash
# Watch training progress
tail -f training.log

# Monitor memory usage
watch -n 1 'ps aux | grep python | grep train'

# Check GPU usage (if available)
nvidia-smi -l 1
```

### Server Monitoring

```bash
# Check server health
curl http://localhost:8000/health

# Monitor server logs
tail -f server.log

# Check memory usage
curl http://localhost:8000/health | jq '.memory_usage'
```

### Extension Debugging

1. **Open VS Code Developer Console**:
   - Help → Toggle Developer Tools
   - Go to Console tab

2. **Enable extension logging**:

   ```json
   {
     "deepseek.logLevel": "debug"
   }
   ```

3. **Check extension status**:
   - Look for "DeepSeek" in status bar
   - Check for error notifications

## Performance Optimization

### Memory Optimization

For 8GB RAM systems:

```json
{
  "training": {
    "batch_size": 2,
    "gradient_accumulation_steps": 8,
    "max_length": 1024
  },
  "optimization": {
    "gradient_checkpointing": true,
    "use_8bit_optimizer": true
  }
}
```

### Latency Optimization

For faster completions:

```json
{
  "generation": {
    "max_tokens": 64,
    "temperature": 0.1
  },
  "context_retrieval": {
    "enable_context": false
  }
}
```

### Quality Optimization

For better completions:

```json
{
  "data": {
    "num_samples": 50000
  },
  "training": {
    "epochs": 5
  },
  "context_retrieval": {
    "enable_context": true,
    "context_snippets": 5
  }
}
```

## Troubleshooting

### Common Issues

1. **Training fails with OOM**:
   - Reduce `batch_size` to 1
   - Increase `gradient_accumulation_steps`
   - Reduce `max_length`

2. **Server won't start**:
   - Check if port is in use: `lsof -i :8000`
   - Verify model path exists
   - Check adapter files are present

3. **No completions in VS Code**:
   - Check server is running
   - Verify extension settings
   - Check network connectivity
   - Look at developer console for errors

4. **Slow completions**:
   - Reduce `max_tokens`
   - Disable context retrieval
   - Check system resources

### Log Analysis

```bash
# Check for errors in training
grep -i error training.log

# Check for warnings in server
grep -i warning server.log

# Monitor completion requests
grep "POST /completions" server.log
```

## Production Deployment

### Security Checklist

- [ ] Change default passwords/keys
- [ ] Configure HTTPS/SSL
- [ ] Set up proper CORS
- [ ] Enable rate limiting
- [ ] Configure firewall rules
- [ ] Set up monitoring/alerting

### Scaling Considerations

- [ ] Use load balancer for multiple servers
- [ ] Implement request queuing
- [ ] Set up health checks
- [ ] Configure auto-scaling
- [ ] Monitor resource usage
- [ ] Plan for model updates

### Backup and Recovery

- [ ] Backup trained adapters
- [ ] Backup configuration files
- [ ] Document recovery procedures
- [ ] Test backup restoration
- [ ] Set up automated backups
