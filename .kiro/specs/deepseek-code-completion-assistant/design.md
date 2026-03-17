# Design Document: DeepSeek Code Completion Assistant

## Overview

The DeepSeek Code Completion Assistant is a locally-running, AI-powered code completion system similar to GitHub Copilot, optimized for MacBook Pro with 8GB RAM. The system fine-tunes DeepSeek-Coder-1.3B using memory-efficient techniques (4-bit quantization, LoRA) and provides real-time code completions through a VS Code extension. The architecture consists of five core modules: Data Module for training data preparation, Training Module for model fine-tuning, Context Retrieval Module for repository-level awareness, Model Serving Module for inference, and IDE Extension for user interaction.

The system operates entirely offline after initial setup, ensuring privacy and low latency. By leveraging 4-bit quantization, the model memory footprint is reduced from ~5.2GB to ~658MB, making it feasible to run on resource-constrained hardware. LoRA (Low-Rank Adaptation) enables efficient fine-tuning with only ~4M trainable parameters, while gradient checkpointing and 8-bit optimizers further reduce memory requirements during training.

## Architecture

```mermaid
graph TD
    A[VS Code Extension] -->|HTTP Request| B[FastAPI Server]
    B -->|Load Model| C[DeepSeek-Coder-1.3B + LoRA]
    B -->|Query Context| D[Context Retrieval Module]
    D -->|TF-IDF Search| E[Repository Index]
    C -->|Generate| B
    B -->|Completion| A

    F[Training Data] -->|Process| G[Data Module]
    G -->|FIM Transform| H[Tokenized Dataset]
    H -->|Fine-tune| I[Training Module]
    I -->|Save| J[LoRA Adapter Weights]
    J -->|Load| C

    style C fill:#f9f,stroke:#333,stroke-width:2px
    style A fill:#bbf,stroke:#333,stroke-width:2px
    style B fill:#bfb,stroke:#333,stroke-width:2px
```

## Main Data Flow

```mermaid
sequenceDiagram
    participant User
    participant VSCode as VS Code Extension
    participant API as FastAPI Server
    participant Context as Context Retrieval
    participant Model as DeepSeek Model

    User->>VSCode: Types code
    VSCode->>API: POST /completions {code, cursor}
```

    API->>Context: Get relevant context
    Context->>API: Return similar code snippets
    API->>Model: Generate completion
    Model->>API: Return completion text
    API->>VSCode: JSON response
    VSCode->>User: Display inline suggestion

````

## Components and Interfaces

### Component 1: Data Module

**Purpose**: Collect, process, and format training data from public code repositories into Fill-in-the-Middle (FIM) examples suitable for code completion training.

**Interface**:
```python
class DataModule:
    def collect_data(self, sources: List[str], languages: List[str]) -> Dataset:
        """Collect code from The Stack and GitHub repositories"""
        pass

    def apply_fim_transform(self, code: str) -> FIMExample:
        """Transform code into Fill-in-the-Middle format"""
        pass

    def tokenize_dataset(self, dataset: Dataset, tokenizer: AutoTokenizer) -> TokenizedDataset:
        """Tokenize FIM examples for model training"""
        pass

    def create_dataloaders(self, dataset: TokenizedDataset, batch_size: int) -> DataLoader:
        """Create memory-efficient dataloaders"""
        pass
````

**Responsibilities**:

- Download and filter code from The Stack dataset (focus on Python, TypeScript, JavaScript)
- Apply FIM transformation: split code into prefix-middle-suffix
- Tokenize using DeepSeek tokenizer with proper special tokens
- Create batched dataloaders with dynamic padding for memory efficiency

### Component 2: Training Module

**Purpose**: Fine-tune DeepSeek-Coder-1.3B using memory-efficient techniques (4-bit quantization, LoRA, gradient checkpointing) to fit within 8GB RAM constraint.

**Interface**:

```python
class TrainingModule:
    def load_base_model(self, model_name: str, quantization_config: BitsAndBytesConfig) -> AutoModelForCausalLM:
        """Load DeepSeek model with 4-bit quantization"""
        pass

    def setup_lora(self, model: AutoModelForCausalLM, lora_config: LoraConfig) -> PeftModel:
        """Apply LoRA adapters to model"""
        pass

    def train(self, model: PeftModel, train_loader: DataLoader, epochs: int) -> TrainingMetrics:
        """Execute fine-tuning with gradient checkpointing"""
        pass

    def save_adapter(self, model: PeftModel, output_path: str) -> None:
        """Save only LoRA adapter weights"""
        pass
```

**Responsibilities**:

- Load DeepSeek-Coder-1.3B with 4-bit quantization (reduces memory from 5.2GB to 658MB)
- Configure LoRA with rank=8, alpha=16, targeting query/value projection layers
- Enable gradient checkpointing to trade compute for memory
- Use 8-bit AdamW optimizer for further memory savings
- Monitor training metrics (loss, perplexity, memory usage)
- Save only adapter weights (~16MB) instead of full model

### Component 3: Context Retrieval Module

**Purpose**: Build and query a repository-level index to provide relevant cross-file context for more accurate completions.

**Interface**:

```python
class ContextRetrievalModule:
    def build_index(self, repo_path: str) -> RepositoryIndex:
        """Build TF-IDF index from repository files"""
        pass

    def extract_features(self, code: str) -> np.ndarray:
        """Extract TF-IDF features from code snippet"""
        pass

    def retrieve_similar(self, query: str, top_k: int = 5) -> List[CodeSnippet]:
        """Retrieve top-k similar code snippets"""
        pass

    def update_index(self, file_path: str, content: str) -> None:
        """Incrementally update index when files change"""
        pass
```

**Responsibilities**:

- Parse repository files and extract code snippets (functions, classes)
- Build TF-IDF vectorizer with code-specific tokenization (preserve identifiers, operators)
- Store index in memory-efficient format (sparse matrices)
- Query index using cosine similarity for relevant context
- Support incremental updates when files are modified
- Filter results by file type and recency

### Component 4: Model Serving Module

**Purpose**: Expose a FastAPI server that loads the quantized model with LoRA adapter and handles completion requests with low latency.

**Interface**:

```python
class ModelServingModule:
    def __init__(self, model_path: str, adapter_path: str):
        """Initialize server with model and adapter"""
        pass

    async def generate_completion(self, request: CompletionRequest) -> CompletionResponse:
        """Generate code completion for given context"""
        pass

    def preprocess_input(self, code: str, cursor_pos: int, context: List[str]) -> str:
        """Format input as FIM prompt with context"""
        pass

    def postprocess_output(self, generated: str) -> str:
        """Clean and format generated completion"""
        pass

    def health_check(self) -> HealthStatus:
        """Return server and model health status"""
        pass
```

**Responsibilities**:

- Load DeepSeek model with 4-bit quantization and LoRA adapter on startup
- Expose REST API endpoints: POST /completions, GET /health
- Parse completion requests (code prefix, cursor position, file context)
- Integrate with Context Retrieval Module for repository context
- Generate completions with temperature=0.2, max_tokens=128
- Apply post-processing (remove incomplete lines, deduplicate)
- Handle concurrent requests with async/await
- Monitor memory usage and request latency

### Component 5: IDE Extension (VS Code)

**Purpose**: Provide seamless inline code completion experience in VS Code by integrating with the local FastAPI server.

**Interface**:

```typescript
class DeepSeekCompletionProvider
  implements vscode.InlineCompletionItemProvider
{
  provideInlineCompletionItems(
    document: vscode.TextDocument,
    position: vscode.Position,
    context: vscode.InlineCompletionContext,
    token: vscode.CancellationToken,
  ): Promise<vscode.InlineCompletionItem[]>;

  async requestCompletion(
    code: string,
    cursorPos: number,
    language: string,
  ): Promise<string>;

  formatCompletion(rawCompletion: string): vscode.InlineCompletionItem;

  checkServerHealth(): Promise<boolean>;
}

class ExtensionManager {
  activate(context: vscode.ExtensionContext): void;
  deactivate(): void;
  registerCommands(): void;
  configureSettings(): ExtensionConfig;
}
```

**Responsibilities**:

- Register as inline completion provider for supported languages (Python, TypeScript, JavaScript)
- Capture user typing events and cursor position
- Debounce requests (300ms delay) to avoid excessive API calls
- Send HTTP requests to local FastAPI server
- Display completions as ghost text inline
- Handle user acceptance (Tab key) or rejection (Esc key)
- Provide configuration options (server URL, timeout, enabled languages)
- Show status bar indicator for server connection
- Log telemetry (completion acceptance rate, latency)

## Data Models

### FIMExample

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class FIMExample:
    prefix: str          # Code before cursor
    middle: str          # Code to predict (ground truth)
    suffix: str          # Code after cursor
    language: str        # Programming language
    file_path: Optional[str] = None

    def to_prompt(self) -> str:
        """Format as FIM prompt for model input"""
        return f"<fim_prefix>{self.prefix}<fim_suffix>{self.suffix}<fim_middle>"
```

**Validation Rules**:

- prefix and suffix must be valid code snippets (parseable)
- middle must be non-empty for training examples
- language must be in supported set: ["python", "typescript", "javascript", "java", "cpp"]
- Combined length (prefix + middle + suffix) must not exceed 2048 tokens

### CompletionRequest

```python
from pydantic import BaseModel, Field
from typing import List, Optional

class CompletionRequest(BaseModel):
    code: str = Field(..., description="Code prefix before cursor")
    cursor_position: int = Field(..., ge=0, description="Cursor position in code")
    language: str = Field(..., description="Programming language")
    file_path: Optional[str] = Field(None, description="Current file path")
    context_snippets: Optional[List[str]] = Field(None, description="Additional context")
    max_tokens: int = Field(128, ge=1, le=512, description="Maximum tokens to generate")
    temperature: float = Field(0.2, ge=0.0, le=1.0, description="Sampling temperature")
```

**Validation Rules**:

- code must be non-empty string
- cursor_position must be within code length
- language must be supported
- max_tokens between 1 and 512
- temperature between 0.0 and 1.0

### CompletionResponse

```python
from pydantic import BaseModel
from typing import Optional

class CompletionResponse(BaseModel):
    completion: str
    confidence: float
    latency_ms: float
    tokens_generated: int
    context_used: bool
    error: Optional[str] = None
```

**Validation Rules**:

- completion can be empty string if generation fails
- confidence between 0.0 and 1.0
- latency_ms must be positive
- tokens_generated must be non-negative
- error is None on success, contains message on failure

### RepositoryIndex

```python
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from scipy.sparse import csr_matrix

@dataclass
class CodeSnippet:
    content: str
    file_path: str
    start_line: int
    end_line: int
    snippet_type: str  # "function", "class", "method"

@dataclass
class RepositoryIndex:
    vectorizer: TfidfVectorizer
    feature_matrix: csr_matrix  # Sparse matrix of TF-IDF features
    snippets: List[CodeSnippet]
    file_to_indices: Dict[str, List[int]]  # Map file paths to snippet indices
```

**Validation Rules**:

- feature_matrix dimensions must match len(snippets)
- All file_path references in snippets must exist in file_to_indices
- snippet_type must be in ["function", "class", "method", "import", "other"]
- start_line <= end_line for all snippets

### TrainingConfig

```python
from dataclasses import dataclass
from transformers import BitsAndBytesConfig
from peft import LoraConfig

@dataclass
class TrainingConfig:
    # Model configuration
    model_name: str = "deepseek-ai/deepseek-coder-1.3b-base"
    quantization_config: BitsAndBytesConfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    # LoRA configuration
    lora_config: LoraConfig = LoraConfig(
        r=8,                    # Rank
        lora_alpha=16,          # Scaling factor
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Training hyperparameters
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_epochs: int = 3
    max_seq_length: int = 2048
    warmup_steps: int = 100

    # Memory optimization
    gradient_checkpointing: bool = True
    use_8bit_optimizer: bool = True
```

**Validation Rules**:

- batch_size \* gradient_accumulation_steps >= 4 (effective batch size)
- learning_rate between 1e-5 and 1e-3
- num_epochs between 1 and 10
- max_seq_length must be power of 2 and <= 4096
- lora_config.r must be between 1 and 64

## Key Functions with Formal Specifications

### Function 1: apply_fim_transform()

```python
def apply_fim_transform(code: str, cursor_ratio: float = None) -> FIMExample:
    """
    Transform complete code into Fill-in-the-Middle format by splitting at cursor position.

    Args:
        code: Complete code snippet
        cursor_ratio: Position to split (0.0-1.0), random if None

    Returns:
        FIMExample with prefix, middle, suffix
    """
    pass
```

**Preconditions:**

- `code` is non-empty string
- `code` contains valid syntax (parseable in target language)
- `cursor_ratio` is None or in range [0.1, 0.9] (avoid edge splits)

**Postconditions:**

- Returns FIMExample where `prefix + middle + suffix == code`
- `middle` is non-empty (at least 1 token)
- Split occurs at token boundary, not mid-token
- If `cursor_ratio` is None, split position is uniformly random in [0.1, 0.9]

**Loop Invariants:** N/A (no loops in core logic)

### Function 2: load_quantized_model()

```python
def load_quantized_model(
    model_name: str,
    quantization_config: BitsAndBytesConfig,
    device_map: str = "auto"
) -> AutoModelForCausalLM:
    """
    Load DeepSeek model with 4-bit quantization for memory efficiency.

    Args:
        model_name: HuggingFace model identifier
        quantization_config: 4-bit quantization settings
        device_map: Device placement strategy

    Returns:
        Quantized model ready for inference or fine-tuning
    """
    pass
```

**Preconditions:**

- `model_name` is valid HuggingFace model identifier
- `quantization_config.load_in_4bit` is True
- Sufficient RAM available (>2GB free for model loading)
- BitsAndBytes library is installed and compatible with system

**Postconditions:**

- Returns model loaded in 4-bit precision
- Model memory footprint is ~658MB (vs ~5.2GB for fp16)
- Model is on correct device (CPU or MPS for Mac)
- Model is in evaluation mode by default
- All linear layers are quantized to 4-bit

**Loop Invariants:** N/A

### Function 3: setup_lora_adapter()

```python
def setup_lora_adapter(
    model: AutoModelForCausalLM,
    lora_config: LoraConfig
) -> PeftModel:
    """
    Apply LoRA adapters to quantized model for parameter-efficient fine-tuning.

    Args:
        model: Base model (quantized)
        lora_config: LoRA configuration (rank, alpha, target modules)

    Returns:
        PeftModel with LoRA adapters attached
    """
    pass
```

**Preconditions:**

- `model` is loaded and quantized
- `lora_config.target_modules` are valid layer names in model
- `lora_config.r` (rank) is between 1 and 64
- `lora_config.task_type` is "CAUSAL_LM"

**Postconditions:**

- Returns PeftModel with LoRA adapters on target modules
- Only ~4M parameters are trainable (vs 1.3B total)
- Base model weights remain frozen
- Adapter weights are initialized randomly
- Model can be trained or used for inference
- Memory overhead is minimal (~16MB for adapters)

**Loop Invariants:**

- For each target module: adapter is correctly attached and trainable

### Function 4: retrieve_similar_snippets()

```python
def retrieve_similar_snippets(
    query: str,
    index: RepositoryIndex,
    top_k: int = 5,
    min_similarity: float = 0.3
) -> List[CodeSnippet]:
    """
    Retrieve most similar code snippets from repository index using TF-IDF cosine similarity.

    Args:
        query: Code snippet to find similar examples for
        index: Pre-built repository index
        top_k: Maximum number of results
        min_similarity: Minimum cosine similarity threshold

    Returns:
        List of similar code snippets, sorted by similarity (descending)
    """
    pass
```

**Preconditions:**

- `query` is non-empty string
- `index` is built and contains at least 1 snippet
- `top_k` is positive integer
- `min_similarity` is in range [0.0, 1.0]

**Postconditions:**

- Returns list of length <= min(top_k, num_snippets_above_threshold)
- All returned snippets have similarity >= min_similarity
- Results are sorted by similarity in descending order
- No duplicate snippets in results
- If no snippets meet threshold, returns empty list

**Loop Invariants:**

- For similarity computation loop: all computed similarities are in [0.0, 1.0]
- For filtering loop: all retained snippets have similarity >= min_similarity

### Function 5: generate_completion()

````python
async def generate_completion(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.2,
    stop_tokens: List[str] = ["\n\n", "```"]
) -> str:
    """
    Generate code completion using fine-tuned model.

    Args:
        model: Fine-tuned model with LoRA adapters
        tokenizer: Tokenizer for encoding/decoding
        prompt: FIM-formatted prompt (prefix + suffix)
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (lower = more deterministic)
        stop_tokens: Tokens that trigger early stopping

    Returns:
        Generated completion text
    """
    pass
````

**Preconditions:**

- `model` is loaded with LoRA adapters
- `tokenizer` matches model's tokenizer
- `prompt` is properly formatted FIM prompt
- `max_tokens` is between 1 and 512
- `temperature` is between 0.0 and 1.0
- Model is in evaluation mode

**Postconditions:**

- Returns generated text (may be empty if no valid completion)
- Generated text length <= max_tokens (in tokens)
- Generation stops at first stop_token or max_tokens
- No special tokens (BOS, EOS, PAD) in output
- Generation time is logged for monitoring
- If generation fails, returns empty string (no exception)

**Loop Invariants:**

- For generation loop: total tokens generated <= max_tokens
- For generation loop: no stop token has been encountered yet

## Algorithmic Pseudocode

### Main Training Algorithm

```python
def train_model(config: TrainingConfig, dataset: TokenizedDataset) -> PeftModel:
    """
    Main training loop with memory-efficient techniques.

    Preconditions:
    - config is valid TrainingConfig
    - dataset contains at least 1000 examples
    - Available RAM >= 6GB

    Postconditions:
    - Returns trained PeftModel with LoRA adapters
    - Adapter weights are saved to disk
    - Training metrics are logged
    """

    # Step 1: Load base model with 4-bit quantization
    model = load_quantized_model(
        config.model_name,
        config.quantization_config
    )

    # Step 2: Apply LoRA adapters
    model = setup_lora_adapter(model, config.lora_config)

    # Step 3: Enable gradient checkpointing for memory efficiency
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Step 4: Setup optimizer (8-bit for memory efficiency)
    optimizer = AdamW8bit(
        model.parameters(),
        lr=config.learning_rate
    )

    # Step 5: Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True
    )

    # Step 6: Training loop
    model.train()
    for epoch in range(config.num_epochs):
        epoch_loss = 0.0

        for step, batch in enumerate(dataloader):
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss / config.gradient_accumulation_steps

            # Backward pass
            loss.backward()

            # Update weights every gradient_accumulation_steps
            if (step + 1) % config.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()

        # Log epoch metrics
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

    # Step 7: Save adapter weights
    model.save_pretrained("./adapters")

    return model
```

**Loop Invariants:**

- Epoch loop: model parameters are updated after each epoch
- Batch loop: gradients are accumulated correctly
- Batch loop: optimizer step occurs every gradient_accumulation_steps

### Context Retrieval Algorithm

```python
def build_repository_index(repo_path: str) -> RepositoryIndex:
    """
    Build TF-IDF index from repository files.

    Preconditions:
    - repo_path is valid directory path
    - Directory contains at least 1 code file

    Postconditions:
    - Returns RepositoryIndex with TF-IDF features
    - All code files are indexed
    - Index is ready for similarity queries
    """

    snippets = []

    # Step 1: Walk repository and extract code snippets
    for file_path in walk_directory(repo_path):
        if is_code_file(file_path):
            content = read_file(file_path)

            # Parse file and extract functions/classes
            parsed = parse_code(content, get_language(file_path))

            for node in parsed.definitions:
                snippet = CodeSnippet(
                    content=node.text,
                    file_path=file_path,
                    start_line=node.start_line,
                    end_line=node.end_line,
                    snippet_type=node.type
                )
                snippets.append(snippet)

    # Step 2: Build TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        tokenizer=code_tokenizer,
        max_features=5000,
        ngram_range=(1, 2)
    )

    # Step 3: Compute TF-IDF features
    texts = [s.content for s in snippets]
    feature_matrix = vectorizer.fit_transform(texts)

    # Step 4: Build file-to-indices mapping
    file_to_indices = {}
    for i, snippet in enumerate(snippets):
        if snippet.file_path not in file_to_indices:
            file_to_indices[snippet.file_path] = []
        file_to_indices[snippet.file_path].append(i)

    return RepositoryIndex(
        vectorizer=vectorizer,
        feature_matrix=feature_matrix,
        snippets=snippets,
        file_to_indices=file_to_indices
    )
```

**Loop Invariants:**

- File walking loop: all processed files are valid code files
- Snippet extraction loop: all snippets have valid start/end lines
- Feature computation: feature_matrix rows correspond to snippets order
- Mapping loop: all indices in file_to_indices are valid snippet indices

### Completion Request Handling Algorithm

```python
async def handle_completion_request(request: CompletionRequest) -> CompletionResponse:
    """
    Process completion request end-to-end.

    Preconditions:
    - request is valid CompletionRequest
    - Model server is running
    - Repository index is built (if context retrieval enabled)

    Postconditions:
    - Returns CompletionResponse with generated completion
    - Request latency is logged
    - Errors are handled gracefully
    """

    start_time = time.time()

    try:
        # Step 1: Extract prefix and suffix from code
        prefix = request.code[:request.cursor_position]
        suffix = request.code[request.cursor_position:]

        # Step 2: Retrieve relevant context (if enabled)
        context_snippets = []
        if context_retrieval_enabled:
            context_snippets = retrieve_similar_snippets(
                query=prefix,
                index=repository_index,
                top_k=3
            )

        # Step 3: Format FIM prompt
        prompt = format_fim_prompt(
            prefix=prefix,
            suffix=suffix,
            context=context_snippets
        )

        # Step 4: Generate completion
        completion = await generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )

        # Step 5: Post-process completion
        completion = postprocess_completion(completion)

        # Step 6: Compute confidence score
        confidence = compute_confidence(completion, prefix)

        latency_ms = (time.time() - start_time) * 1000

        return CompletionResponse(
            completion=completion,
            confidence=confidence,
            latency_ms=latency_ms,
            tokens_generated=len(tokenizer.encode(completion)),
            context_used=len(context_snippets) > 0,
            error=None
        )

    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        return CompletionResponse(
            completion="",
            confidence=0.0,
            latency_ms=latency_ms,
            tokens_generated=0,
            context_used=False,
            error=str(e)
        )
```

**Loop Invariants:** N/A (no explicit loops, async operations)

## Example Usage

### Training Example

```python
from transformers import AutoTokenizer
from datasets import load_dataset

# Step 1: Load and prepare data
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
dataset = load_dataset("bigcode/the-stack", data_dir="data/python", split="train[:10000]")

# Step 2: Apply FIM transformation
def transform_example(example):
    fim = apply_fim_transform(example["content"])
    return {
        "text": fim.to_prompt(),
        "labels": tokenizer.encode(fim.middle)
    }

dataset = dataset.map(transform_example)

# Step 3: Configure training
config = TrainingConfig(
    model_name="deepseek-ai/deepseek-coder-1.3b-base",
    batch_size=4,
    gradient_accumulation_steps=4,
    num_epochs=3,
    learning_rate=2e-4
)

# Step 4: Train model
model = train_model(config, dataset)

# Step 5: Save adapter
model.save_pretrained("./deepseek-adapters")
```

### Inference Example (FastAPI Server)

```python
from fastapi import FastAPI
from peft import PeftModel
import torch

app = FastAPI()

# Load model on startup
@app.on_event("startup")
async def load_model():
    global model, tokenizer

    # Load base model with 4-bit quantization
    model = load_quantized_model(
        "deepseek-ai/deepseek-coder-1.3b-base",
        BitsAndBytesConfig(load_in_4bit=True)
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(model, "./deepseek-adapters")
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")

@app.post("/completions")
async def complete(request: CompletionRequest) -> CompletionResponse:
    return await handle_completion_request(request)

@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}
```

### VS Code Extension Example

```typescript
import * as vscode from "vscode";
import axios from "axios";

class DeepSeekCompletionProvider
  implements vscode.InlineCompletionItemProvider
{
  private serverUrl: string = "http://localhost:8000";
  private debounceTimer: NodeJS.Timeout | null = null;

  async provideInlineCompletionItems(
    document: vscode.TextDocument,
    position: vscode.Position,
    context: vscode.InlineCompletionContext,
    token: vscode.CancellationToken,
  ): Promise<vscode.InlineCompletionItem[]> {
    // Debounce requests
    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer);
    }

    return new Promise((resolve) => {
      this.debounceTimer = setTimeout(async () => {
        try {
          const code = document.getText();
          const cursorPos = document.offsetAt(position);

          // Request completion from server
          const response = await axios.post(
            `${this.serverUrl}/completions`,
            {
              code: code,
              cursor_position: cursorPos,
              language: document.languageId,
              max_tokens: 128,
              temperature: 0.2,
            },
            { timeout: 3000 },
          );

          if (response.data.completion) {
            const item = new vscode.InlineCompletionItem(
              response.data.completion,
              new vscode.Range(position, position),
            );
            resolve([item]);
          } else {
            resolve([]);
          }
        } catch (error) {
          console.error("Completion request failed:", error);
          resolve([]);
        }
      }, 300); // 300ms debounce
    });
  }
}

export function activate(context: vscode.ExtensionContext) {
  const provider = new DeepSeekCompletionProvider();

  // Register completion provider for supported languages
  const languages = ["python", "typescript", "javascript", "java", "cpp"];
  const disposable = vscode.languages.registerInlineCompletionItemProvider(
    languages,
    provider,
  );

  context.subscriptions.push(disposable);

  // Add status bar item
  const statusBar = vscode.window.createStatusBarItem(
    vscode.StatusBarAlignment.Right,
    100,
  );
  statusBar.text = "$(zap) DeepSeek";
  statusBar.show();
  context.subscriptions.push(statusBar);
}
```

### Context Retrieval Example

```python
# Build repository index
index = build_repository_index("./my-project")

# Query for similar code
query_code = """
def calculate_total(items):
    total = 0
"""

similar_snippets = retrieve_similar_snippets(
    query=query_code,
    index=index,
    top_k=5,
    min_similarity=0.3
)

# Use similar snippets as context
for snippet in similar_snippets:
    print(f"File: {snippet.file_path}")
    print(f"Lines: {snippet.start_line}-{snippet.end_line}")
    print(f"Code:\n{snippet.content}\n")
```

## Correctness Properties

_A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees._

### Property 1: FIM Round-Trip Preservation

_For any_ valid code snippet, applying FIM transformation and then concatenating prefix, middle, and suffix should produce the original code.

**Validates: Requirements 1.5, 12.2**

### Property 2: Language Filtering Correctness

_For any_ collection of code files and specified language set, filtering should return only files in the specified languages.

**Validates: Requirement 1.2**

### Property 3: FIM Split Position Bounds

_For any_ code snippet, the FIM transformation split position should be between 10% and 90% of the code length.

**Validates: Requirement 1.4**

### Property 4: Token Length Constraint

_For any_ FIM example, the combined token length of prefix, middle, and suffix should not exceed 2048 tokens.

**Validates: Requirements 1.8, 12.3**

### Property 5: LoRA Parameter Efficiency

_For any_ model with LoRA adapters applied, the ratio of trainable parameters to total parameters should be less than 1%.

**Validates: Requirement 2.5**

### Property 6: Memory Constraint Satisfaction

_For any_ system operation (training or inference), peak memory usage should not exceed 7GB.

**Validates: Requirements 2.9, 8.1, 8.2**

### Property 7: Context Similarity Threshold

_For any_ query to the repository index with minimum similarity threshold, all returned snippets should have cosine similarity greater than or equal to the threshold.

**Validates: Requirement 3.6**

### Property 8: Context Sorting Order

_For any_ query to the repository index, returned snippets should be sorted by similarity in descending order.

**Validates: Requirement 3.7**

### Property 9: Prefix and Suffix Extraction

_For any_ code string and cursor position within bounds, extracting prefix and suffix should split the code correctly at the cursor position.

**Validates: Requirement 4.6**

### Property 10: Completion Latency Bound

_For any_ completion request, the response latency should not exceed 2000 milliseconds.

**Validates: Requirements 4.13, 8.3, 8.4**

### Property 11: Request Rate Limiting

_For any_ client, the number of requests sent per second should not exceed 10.

**Validates: Requirements 8.8, 9.7**

### Property 12: Directory Traversal Prevention

_For any_ file path input containing directory traversal patterns (../, ..\), the system should reject the path and prevent access.

**Validates: Requirement 9.5**

### Property 13: Input Length Limit

_For any_ completion request, the input code length should not exceed 10,000 characters.

**Validates: Requirement 9.6**

### Property 14: Snippet Line Order Invariant

_For any_ code snippet extracted during indexing, the start_line should be less than or equal to end_line.

**Validates: Requirement 12.4**

### Property 15: Similarity Range Validation

_For any_ similarity threshold parameter, the value should be between 0.0 and 1.0 inclusive.

**Validates: Requirement 12.5**

### Property 16: Cursor Position Validation

_For any_ completion request, the cursor position should be within the bounds of the code length (0 to len(code)).

**Validates: Requirement 12.6**

### Property 17: Temperature Range Validation

_For any_ completion request, the temperature parameter should be between 0.0 and 1.0 inclusive.

**Validates: Requirement 12.7**

### Property 18: Max Tokens Range Validation

_For any_ completion request, the max_tokens parameter should be between 1 and 512 inclusive.

**Validates: Requirement 12.8**

### Property 19: Non-Empty FIM Components

_For any_ FIM example created during training, the prefix, middle, and suffix components should all be non-empty strings.

**Validates: Requirement 12.1**

### Property 20: Model Quantization Correctness

_For any_ test input, the perplexity difference between 4-bit quantized model output and fp16 model output should be less than or equal to 5%.

**Validates: Requirement 2.1**

## Error Handling

### Error Scenario 1: Model Loading Failure

**Condition**: Model files are corrupted or missing, or insufficient memory to load model

**Response**:

- Log detailed error message with stack trace
- Return HTTP 503 Service Unavailable from health endpoint
- Retry loading with exponential backoff (3 attempts)
- If all retries fail, exit server with error code

**Recovery**:

- Re-download model files from HuggingFace
- Verify file checksums
- Check available memory before loading
- Provide clear error message to user

### Error Scenario 2: Out of Memory During Training

**Condition**: Training exceeds 8GB RAM limit, causing OOM error

**Response**:

- Catch OOM exception and log memory usage at failure point
- Save checkpoint of current training progress
- Terminate training gracefully
- Provide recommendations for reducing memory usage

**Recovery**:

- Reduce batch size (e.g., from 4 to 2)
- Increase gradient accumulation steps (maintain effective batch size)
- Reduce max sequence length (e.g., from 2048 to 1024)
- Enable more aggressive gradient checkpointing
- Restart training from last checkpoint

### Error Scenario 3: Invalid Completion Request

**Condition**: Request contains invalid parameters (empty code, negative cursor position, unsupported language)

**Response**:

- Validate request using Pydantic model
- Return HTTP 400 Bad Request with detailed error message
- Log validation errors for monitoring
- Do not attempt to generate completion

**Recovery**:

- Extension should validate input before sending request
- Display user-friendly error message in VS Code
- Provide guidance on fixing the issue

### Error Scenario 4: Generation Timeout

**Condition**: Model generation takes longer than timeout threshold (3 seconds)

**Response**:

- Cancel generation using cancellation token
- Return partial completion if available
- Log timeout event with input length and context size
- Return HTTP 504 Gateway Timeout

**Recovery**:

- Reduce max_tokens for subsequent requests
- Check if model is overloaded (too many concurrent requests)
- Consider caching frequent completions
- Display timeout message to user

### Error Scenario 5: Context Retrieval Failure

**Condition**: Repository index is not built or corrupted, or file system access fails

**Response**:

- Catch exception and log error details
- Continue with completion request without context
- Set `context_used=False` in response
- Return warning in response metadata

**Recovery**:

- Rebuild repository index in background
- Verify file system permissions
- Fall back to completion without context (degraded mode)
- Notify user that context retrieval is unavailable

### Error Scenario 6: Server Connection Failure (Extension)

**Condition**: FastAPI server is not running or unreachable

**Response**:

- Catch network error in extension
- Display status bar warning: "DeepSeek: Server Offline"
- Do not show completion suggestions
- Log connection attempts for debugging

**Recovery**:

- Retry connection with exponential backoff
- Check server health endpoint periodically
- Provide command to start server from extension
- Show notification with instructions to start server

## Testing Strategy

### Unit Testing Approach

**Scope**: Test individual functions and components in isolation

**Key Test Cases**:

1. FIM transformation with various code samples (Python, TypeScript, JavaScript)
2. Model loading with different quantization configs
3. LoRA adapter setup and parameter counting
4. Context retrieval with known similar/dissimilar pairs
5. Completion post-processing (remove incomplete lines, deduplicate)
6. Request validation with valid/invalid inputs

**Coverage Goals**: >80% code coverage for core modules

**Tools**: pytest, unittest.mock for mocking external dependencies

### Property-Based Testing Approach

**Scope**: Test system properties that must hold for all inputs

**Property Test Library**: Hypothesis (Python), fast-check (TypeScript)

**Key Properties to Test**:

1. **FIM Preservation Property**:
   - Generate random valid code snippets
   - Apply FIM transformation
   - Verify: prefix + middle + suffix = original code
   - Test with various languages and edge cases

2. **Memory Constraint Property**:
   - Generate random batch sizes (1-16)
   - Run inference with each batch size
   - Verify: peak memory usage < 7GB
   - Test with various input lengths

3. **Context Retrieval Threshold Property**:
   - Generate random code queries
   - Retrieve similar snippets with random threshold
   - Verify: all results have similarity >= threshold
   - Test with various repository sizes

4. **Completion Latency Property**:
   - Generate random completion requests
   - Measure latency for each request
   - Verify: latency < 2000ms
   - Test with various input lengths and context sizes

5. **Request Validation Property**:
   - Generate random request parameters
   - Validate using Pydantic model
   - Verify: invalid requests are rejected with appropriate errors
   - Test boundary conditions (empty strings, negative numbers, etc.)

**Execution**: Run property tests with 100+ random examples per property

### Integration Testing Approach

**Scope**: Test end-to-end workflows across multiple components

**Key Integration Tests**:

1. **Training Pipeline**:
   - Load small dataset (100 examples)
   - Run training for 1 epoch
   - Verify: adapter weights are saved correctly
   - Verify: memory usage stays within bounds
   - Verify: loss decreases

2. **Inference Pipeline**:
   - Start FastAPI server
   - Send completion request
   - Verify: response contains valid completion
   - Verify: latency is acceptable
   - Verify: context is retrieved and used

3. **Extension Integration**:
   - Simulate typing in VS Code
   - Trigger completion provider
   - Verify: request is sent to server
   - Verify: completion is displayed inline
   - Verify: user can accept/reject completion

4. **Context Retrieval Integration**:
   - Build index from test repository
   - Query with various code snippets
   - Verify: relevant snippets are retrieved
   - Verify: retrieved context improves completion quality

5. **Error Handling Integration**:
   - Simulate various error conditions (OOM, timeout, invalid request)
   - Verify: errors are handled gracefully
   - Verify: system recovers or provides clear error messages

**Tools**: pytest for Python, Jest for TypeScript, Docker for isolated test environments

## Performance Considerations

### Memory Optimization

**Target**: Operate within 8GB RAM constraint on MacBook Pro

**Techniques**:

1. **4-bit Quantization**: Reduces model size from 5.2GB to 658MB (87% reduction)
2. **LoRA Adapters**: Only 16MB additional memory for adapters
3. **Gradient Checkpointing**: Trade compute for memory during training (2-3x memory reduction)
4. **8-bit Optimizer**: Reduces optimizer state memory by 50%
5. **Dynamic Batching**: Adjust batch size based on available memory
6. **Sparse Context Index**: Use scipy sparse matrices for TF-IDF features

**Monitoring**: Track peak memory usage, log warnings at 6GB, error at 7GB

### Latency Optimization

**Target**: <500ms P95 latency for completion requests

**Techniques**:

1. **Model Caching**: Keep model loaded in memory (avoid reload overhead)
2. **KV Cache**: Cache key-value pairs during generation for faster decoding
3. **Batch Inference**: Process multiple requests together when possible
4. **Async Processing**: Use FastAPI async handlers for non-blocking I/O
5. **Context Pruning**: Limit context to top-3 most relevant snippets
6. **Early Stopping**: Stop generation at first stop token (avoid unnecessary computation)

**Monitoring**: Log P50, P95, P99 latencies, alert if P95 > 1000ms

### Throughput Optimization

**Target**: Support 10+ concurrent users on single MacBook Pro

**Techniques**:

1. **Request Queuing**: Queue requests when server is busy, process sequentially
2. **Debouncing**: Extension waits 300ms before sending request (reduce unnecessary requests)
3. **Caching**: Cache completions for identical prefixes (TTL: 5 minutes)
4. **Connection Pooling**: Reuse HTTP connections between extension and server
5. **Lazy Index Loading**: Load repository index on-demand, not at startup

**Monitoring**: Track concurrent requests, queue length, cache hit rate

### Disk I/O Optimization

**Target**: Minimize disk access during inference

**Techniques**:

1. **Model Preloading**: Load model at server startup, keep in memory
2. **Index Persistence**: Save repository index to disk, reload on startup
3. **Incremental Updates**: Update index incrementally instead of full rebuild
4. **Memory-Mapped Files**: Use mmap for large index files

## Security Considerations

### Code Privacy

**Threat**: User code sent to external servers

**Mitigation**:

- All processing happens locally (no external API calls)
- Model runs on user's machine
- No telemetry or code logging by default
- User can enable opt-in telemetry (anonymized metrics only)

### Model Security

**Threat**: Malicious model weights injected during download

**Mitigation**:

- Verify model checksums from HuggingFace
- Use HTTPS for model downloads
- Pin model versions in configuration
- Provide option to use local model files (no download)

### Input Validation

**Threat**: Malicious input causing server crash or code injection

**Mitigation**:

- Validate all request parameters using Pydantic
- Limit input length (max 10,000 characters)
- Sanitize file paths (prevent directory traversal)
- Timeout long-running requests (3 second limit)
- Rate limiting per client (10 requests/second)

### Dependency Security

**Threat**: Vulnerable dependencies in Python/TypeScript packages

**Mitigation**:

- Pin dependency versions in requirements.txt and package.json
- Run security audits: `pip-audit`, `npm audit`
- Update dependencies regularly
- Use virtual environments to isolate dependencies

### File System Access

**Threat**: Unauthorized access to user files

**Mitigation**:

- Repository index only accesses files in specified directory
- No write access to user files (read-only)
- Respect .gitignore patterns
- User must explicitly enable context retrieval

## Dependencies

### Python Dependencies

**Core Libraries**:

- `torch>=2.0.0` - PyTorch for model training and inference
- `transformers>=4.35.0` - HuggingFace transformers for model loading
- `peft>=0.6.0` - Parameter-Efficient Fine-Tuning (LoRA)
- `bitsandbytes>=0.41.0` - 4-bit quantization
- `fastapi>=0.104.0` - Web server for model serving
- `uvicorn>=0.24.0` - ASGI server for FastAPI
- `pydantic>=2.0.0` - Request/response validation

**Data Processing**:

- `datasets>=2.14.0` - HuggingFace datasets for training data
- `scikit-learn>=1.3.0` - TF-IDF vectorization for context retrieval
- `scipy>=1.11.0` - Sparse matrix operations
- `numpy>=1.24.0` - Numerical operations

**Testing**:

- `pytest>=7.4.0` - Unit testing framework
- `hypothesis>=6.88.0` - Property-based testing
- `pytest-asyncio>=0.21.0` - Async test support

**Utilities**:

- `tree-sitter>=0.20.0` - Code parsing for context extraction
- `aiohttp>=3.9.0` - Async HTTP client
- `python-dotenv>=1.0.0` - Environment configuration

### TypeScript Dependencies (VS Code Extension)

**Core Libraries**:

- `vscode` - VS Code extension API
- `axios>=1.6.0` - HTTP client for server requests

**Development**:

- `@types/vscode` - TypeScript types for VS Code API
- `@types/node` - Node.js types
- `typescript>=5.0.0` - TypeScript compiler
- `esbuild>=0.19.0` - Fast bundler for extension

**Testing**:

- `@vscode/test-electron` - VS Code extension testing
- `jest>=29.0.0` - Testing framework
- `fast-check>=3.13.0` - Property-based testing

### System Dependencies

**Required**:

- Python 3.9+ (for modern type hints and async support)
- Node.js 18+ (for VS Code extension development)
- macOS 12+ (for MPS acceleration support)
- 8GB RAM minimum
- 10GB disk space (for model and dependencies)

**Optional**:

- Git (for repository indexing)
- VS Code 1.80+ (for extension)

### External Services

**Model Source**:

- HuggingFace Hub (for downloading DeepSeek-Coder-1.3B)
- The Stack dataset (for training data)

**Note**: After initial download, system operates fully offline.
