# Data Module

The Data Module is responsible for collecting, processing, and formatting training data from public code repositories into Fill-in-the-Middle (FIM) examples suitable for code completion training.

## Components

### 1. FIM Transformation (`fim_transform.py`)

Transforms complete code into Fill-in-the-Middle format by splitting at a cursor position.

**Function**: `apply_fim_transform(code, language, cursor_ratio, file_path)`

**Features**:

- Splits code at random position (10%-90% by default)
- Ensures prefix, middle, and suffix are all non-empty
- Validates round-trip: prefix + middle + suffix = original code
- Supports custom cursor ratios

**Example**:

```python
from data_module import apply_fim_transform

code = "def hello():\n    print('world')"
fim = apply_fim_transform(code, language="python")

print(fim.to_prompt())
# Output: <fim_prefix>def hello():<fim_suffix>print('world')<fim_middle>\n
```

### 2. Data Collection (`data_collection.py`)

Collects code from The Stack dataset filtered by programming languages.

**Function**: `collect_data(languages, num_samples, split)`

**Supported Languages**:

- Python
- TypeScript
- JavaScript
- Java
- C++

**Example**:

```python
from data_module import collect_data

# Collect 1000 Python samples
dataset = collect_data(
    languages=["python"],
    num_samples=1000,
    split="train"
)
```

### 3. Tokenization (`tokenization.py`)

Tokenizes FIM examples using DeepSeek tokenizer with proper special tokens.

**Functions**:

- `tokenize_dataset(dataset, tokenizer, max_length, apply_fim)`
- `create_dataloaders(dataset, tokenizer, batch_size, shuffle)`

**Features**:

- Applies FIM special tokens (<fim_prefix>, <fim_suffix>, <fim_middle>)
- Dynamic padding for memory efficiency
- Filters sequences exceeding max_length
- Creates batched dataloaders

**Example**:

```python
from transformers import AutoTokenizer
from data_module import tokenize_dataset, create_dataloaders

tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
tokenized = tokenize_dataset(dataset, tokenizer, max_length=2048)
dataloader = create_dataloaders(tokenized, tokenizer, batch_size=4)
```

## Data Models

### FIMExample

Dataclass representing a Fill-in-the-Middle example.

**Fields**:

- `prefix`: Code before cursor
- `middle`: Code to predict (ground truth)
- `suffix`: Code after cursor
- `language`: Programming language
- `file_path`: Optional file path

**Methods**:

- `to_prompt()`: Format as FIM prompt for model input
- `validate()`: Validate example integrity

## Validation Rules

### FIM Transformation

- Code must be non-empty
- cursor_ratio must be between 0.1 and 0.9
- All components (prefix, middle, suffix) must be non-empty
- Round-trip must preserve original code

### Data Collection

- Languages must be in supported set
- At least one language must be specified

### Tokenization

- max_length must be positive
- Combined token length must not exceed max_length
- batch_size must be positive

## Testing

Run tests with:

```bash
pytest tests/test_data_module.py -v
pytest tests/test_tokenization.py -v
pytest tests/test_data_collection.py -v
```

## Requirements

See `requirements.txt` for dependencies:

- transformers>=4.35.0
- datasets>=2.14.0
- torch>=2.0.0
- numpy>=1.24.0
