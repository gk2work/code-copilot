# Configuration Guide

This document describes all configuration options for the DeepSeek Code Completion Assistant.

## Server Configuration (.env file)

The server can be configured using environment variables or a `.env` file. Copy `.env.example` to `.env` and modify as needed.

### Model Configuration

| Variable     | Default                                | Description                            |
| ------------ | -------------------------------------- | -------------------------------------- |
| `MODEL_PATH` | `./adapters`                           | Path to trained LoRA adapter directory |
| `BASE_MODEL` | `deepseek-ai/deepseek-coder-1.3b-base` | Base model from HuggingFace            |

### Server Configuration

| Variable  | Default     | Description                                                   |
| --------- | ----------- | ------------------------------------------------------------- |
| `HOST`    | `127.0.0.1` | Host address to bind server to                                |
| `PORT`    | `8000`      | Port number to bind server to                                 |
| `WORKERS` | `1`         | Number of worker processes (keep at 1 for memory constraints) |

### Context Retrieval Configuration

| Variable           | Default | Description                             |
| ------------------ | ------- | --------------------------------------- |
| `ENABLE_CONTEXT`   | `true`  | Enable repository context retrieval     |
| `REPO_PATH`        | `.`     | Path to repository for context indexing |
| `CONTEXT_SNIPPETS` | `3`     | Number of context snippets to retrieve  |
| `MIN_SIMILARITY`   | `0.3`   | Minimum similarity threshold (0.0-1.0)  |

### Generation Configuration

| Variable      | Default | Description                                                |
| ------------- | ------- | ---------------------------------------------------------- |
| `MAX_TOKENS`  | `128`   | Maximum tokens to generate (1-512)                         |
| `TEMPERATURE` | `0.2`   | Sampling temperature (0.0-1.0, lower = more deterministic) |
| `TIMEOUT`     | `30`    | Request timeout in seconds                                 |

### System Configuration

| Variable       | Default | Description                                  |
| -------------- | ------- | -------------------------------------------- |
| `DEVICE`       | `auto`  | Device to use (`auto`, `cpu`, `cuda`, `mps`) |
| `MEMORY_LIMIT` | `7.0`   | Memory limit in GB                           |

### Logging Configuration

| Variable    | Default      | Description                                         |
| ----------- | ------------ | --------------------------------------------------- |
| `LOG_LEVEL` | `INFO`       | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LOG_FILE`  | `server.log` | Log file path                                       |

## Training Configuration (training_config.json)

Training can be configured using a JSON file or command-line arguments.

### Data Configuration

```json
{
  "data": {
    "languages": ["python", "typescript", "javascript", "java", "cpp"],
    "num_samples": 10000,
    "max_length": 2048,
    "sources": ["bigcode/the-stack"]
  }
}
```

| Field         | Default                                  | Description                       |
| ------------- | ---------------------------------------- | --------------------------------- |
| `languages`   | `["python", "typescript", "javascript"]` | Programming languages to include  |
| `num_samples` | `10000`                                  | Number of code samples to collect |
| `max_length`  | `2048`                                   | Maximum sequence length in tokens |
| `sources`     | `["bigcode/the-stack"]`                  | Data sources to use               |

### Model Configuration

```json
{
  "model": {
    "model_name": "deepseek-ai/deepseek-coder-1.3b-base",
    "device": "auto"
  }
}
```

| Field        | Default                                | Description                 |
| ------------ | -------------------------------------- | --------------------------- |
| `model_name` | `deepseek-ai/deepseek-coder-1.3b-base` | Base model from HuggingFace |
| `device`     | `auto`                                 | Device to use for training  |

### Training Configuration

```json
{
  "training": {
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "epochs": 3,
    "warmup_steps": 100,
    "save_steps": 500
  }
}
```

| Field                         | Default | Description                   |
| ----------------------------- | ------- | ----------------------------- |
| `batch_size`                  | `4`     | Training batch size           |
| `gradient_accumulation_steps` | `4`     | Gradient accumulation steps   |
| `learning_rate`               | `2e-4`  | Learning rate (1e-5 to 1e-3)  |
| `epochs`                      | `3`     | Number of training epochs     |
| `warmup_steps`                | `100`   | Number of warmup steps        |
| `save_steps`                  | `500`   | Save checkpoint every N steps |

### LoRA Configuration

```json
{
  "lora": {
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"]
  }
}
```

| Field            | Default                | Description                                |
| ---------------- | ---------------------- | ------------------------------------------ |
| `lora_rank`      | `8`                    | LoRA rank (1-64, higher = more parameters) |
| `lora_alpha`     | `16`                   | LoRA alpha scaling factor                  |
| `lora_dropout`   | `0.05`                 | LoRA dropout rate                          |
| `target_modules` | `["q_proj", "v_proj"]` | Target modules for LoRA                    |

### Optimization Configuration

```json
{
  "optimization": {
    "gradient_checkpointing": true,
    "use_8bit_optimizer": true,
    "memory_limit": 7.0
  }
}
```

| Field                    | Default | Description                   |
| ------------------------ | ------- | ----------------------------- |
| `gradient_checkpointing` | `true`  | Enable gradient checkpointing |
| `use_8bit_optimizer`     | `true`  | Use 8-bit AdamW optimizer     |
| `memory_limit`           | `7.0`   | Memory limit in GB            |

## VS Code Extension Configuration

The extension can be configured through VS Code settings.

### Settings

| Setting                     | Default                                                 | Description                     |
| --------------------------- | ------------------------------------------------------- | ------------------------------- |
| `deepseek.serverUrl`        | `http://localhost:8000`                                 | URL of the completion server    |
| `deepseek.timeout`          | `3000`                                                  | Request timeout in milliseconds |
| `deepseek.enabledLanguages` | `["python", "typescript", "javascript", "java", "cpp"]` | Enabled languages               |
| `deepseek.debounceDelay`    | `300`                                                   | Debounce delay in milliseconds  |

### Commands

| Command                     | Description              |
| --------------------------- | ------------------------ |
| `deepseek.toggleCompletion` | Toggle completion on/off |

### Keybindings

| Key      | Command           | When                      |
| -------- | ----------------- | ------------------------- |
| `Tab`    | Accept completion | Inline suggestion visible |
| `Escape` | Reject completion | Inline suggestion visible |

## Performance Tuning

### Memory Optimization

For systems with limited memory (8GB):

1. **Reduce batch size**: Set `batch_size` to 2 or 1
2. **Increase gradient accumulation**: Set `gradient_accumulation_steps` to 8 or 16
3. **Reduce sequence length**: Set `max_length` to 1024
4. **Enable optimizations**: Ensure `gradient_checkpointing` and `use_8bit_optimizer` are true

### Latency Optimization

For faster completions:

1. **Reduce max tokens**: Set `MAX_TOKENS` to 64 or 32
2. **Lower temperature**: Set `TEMPERATURE` to 0.1 for more deterministic output
3. **Disable context**: Set `ENABLE_CONTEXT` to false
4. **Reduce context snippets**: Set `CONTEXT_SNIPPETS` to 1

### Quality Optimization

For better completion quality:

1. **Increase training data**: Set `num_samples` to 50000 or more
2. **Train longer**: Set `epochs` to 5 or more
3. **Enable context**: Set `ENABLE_CONTEXT` to true
4. **Increase context snippets**: Set `CONTEXT_SNIPPETS` to 5

## Troubleshooting

### Common Issues

1. **Out of Memory Error**
   - Reduce `batch_size` to 1
   - Increase `gradient_accumulation_steps`
   - Reduce `max_length` to 1024
   - Check `MEMORY_LIMIT` setting

2. **Server Won't Start**
   - Check if port is already in use
   - Verify `MODEL_PATH` exists
   - Check adapter files are present
   - Review server logs

3. **No Completions**
   - Check server is running (`GET /health`)
   - Verify extension settings
   - Check network connectivity
   - Review extension logs

4. **Slow Completions**
   - Reduce `MAX_TOKENS`
   - Disable context retrieval
   - Check system resources
   - Consider using CPU instead of GPU

### Log Files

- **Training logs**: `training.log`
- **Server logs**: `server.log`
- **Extension logs**: VS Code Developer Console

### Health Checks

- **Server health**: `GET http://localhost:8000/health`
- **Memory usage**: Check logs for memory warnings
- **Model loading**: Check startup logs for errors

## Security Considerations

### Production Deployment

1. **Change default host**: Set `HOST` to `0.0.0.0` only if needed
2. **Use HTTPS**: Configure reverse proxy with SSL
3. **Set allowed origins**: Configure CORS properly
4. **Add authentication**: Implement API key authentication
5. **Rate limiting**: Monitor and adjust rate limits
6. **Input validation**: Ensure all inputs are validated

### Privacy

1. **Local processing**: All code stays on your machine
2. **No telemetry**: Disable telemetry in production
3. **Secure storage**: Protect model files and adapters
4. **Network isolation**: Use firewall rules if needed
