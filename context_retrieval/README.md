# Context Retrieval Module

The Context Retrieval Module provides repository-level code indexing and similarity search for the DeepSeek Code Completion Assistant. It enables the system to retrieve relevant code snippets from the repository to provide better context for code completions.

## Features

- **Code Snippet Extraction**: Parse code files using tree-sitter to extract functions, classes, and methods
- **TF-IDF Indexing**: Build memory-efficient sparse matrix index for fast similarity search
- **Similarity-Based Retrieval**: Find relevant code snippets using cosine similarity
- **Incremental Updates**: Update index when files are modified without full rebuild
- **.gitignore Support**: Respect .gitignore patterns during indexing

## Supported Languages

- Python (.py)
- JavaScript (.js)
- TypeScript (.ts, .tsx)

## Installation

The module requires the following dependencies (already in requirements.txt):

```bash
pip install scikit-learn scipy tree-sitter tree-sitter-python tree-sitter-javascript tree-sitter-typescript
```

## Usage

### Building a Repository Index

```python
from context_retrieval import build_repository_index

# Build index from repository
index = build_repository_index(
    repo_path="./my-project",
    respect_gitignore=True  # Respect .gitignore patterns
)

print(f"Indexed {len(index.snippets)} code snippets")
```

### Retrieving Similar Snippets

```python
from context_retrieval import retrieve_similar_snippets

# Query with code snippet
query_code = """
def calculate_total(items):
    total = 0
    for item in items:
        total += item.price
    return total
"""

# Retrieve top 5 similar snippets
similar_snippets = retrieve_similar_snippets(
    query=query_code,
    index=index,
    top_k=5,
    min_similarity=0.3  # Minimum cosine similarity threshold
)

# Display results
for snippet in similar_snippets:
    print(f"File: {snippet.file_path}")
    print(f"Lines: {snippet.start_line}-{snippet.end_line}")
    print(f"Type: {snippet.snippet_type}")
    print(f"Code:\n{snippet.content}\n")
```

### Incremental Index Updates

```python
from context_retrieval import update_index

# Update index when a file is modified
updated_index = update_index(
    index=index,
    file_path="./my-project/src/utils.py",
    content=new_file_content  # Optional, reads from file if None
)
```

### Extracting Snippets from a File

```python
from context_retrieval import extract_snippets

# Extract code snippets from a file
snippets = extract_snippets("./my-project/src/main.py")

for snippet in snippets:
    print(f"{snippet.snippet_type}: {snippet.start_line}-{snippet.end_line}")
```

## Architecture

### Components

1. **snippet_extraction.py**: Tree-sitter based code parsing and snippet extraction
2. **indexing.py**: TF-IDF index building and similarity search
3. **gitignore.py**: .gitignore pattern parsing and file filtering

### Data Models

#### CodeSnippet

```python
@dataclass
class CodeSnippet:
    content: str          # Code snippet text
    file_path: str        # Path to source file
    start_line: int       # Starting line number (1-indexed)
    end_line: int         # Ending line number (1-indexed)
    snippet_type: str     # "function", "class", or "method"
```

#### RepositoryIndex

```python
@dataclass
class RepositoryIndex:
    vectorizer: TfidfVectorizer           # TF-IDF vectorizer
    feature_matrix: csr_matrix            # Sparse TF-IDF features
    snippets: List[CodeSnippet]           # All extracted snippets
    file_to_indices: Dict[str, List[int]] # File path to snippet indices
```

## Performance

- **Memory Efficiency**: Uses sparse matrices for TF-IDF features
- **Indexing Speed**: ~60 seconds for 1000 files (as per requirements)
- **Query Speed**: Sub-second similarity search for typical repositories
- **Storage**: Sparse matrix format minimizes memory footprint

## Testing

The module includes comprehensive tests:

- **Property-Based Tests**: Verify correctness properties using Hypothesis
  - Property 14: Snippet Line Order Invariant
  - Property 7: Context Similarity Threshold
  - Property 8: Context Sorting Order
  - Property 15: Similarity Range Validation

- **Unit Tests**: Test individual functions and edge cases
- **Integration Tests**: Test end-to-end workflows

Run tests:

```bash
pytest tests/test_context_retrieval.py -v
```

## Requirements Validated

This implementation validates the following requirements from the design document:

- **Requirement 3.1**: Build TF-IDF index from repository files
- **Requirement 3.2**: Parse code files and extract functions, classes, methods
- **Requirement 3.3**: Record file path, start line, end line, snippet type
- **Requirement 3.4**: Use code-specific tokenization preserving identifiers
- **Requirement 3.5**: Store index in sparse matrix format
- **Requirement 3.6**: Return snippets with similarity >= threshold
- **Requirement 3.7**: Sort results by similarity descending
- **Requirement 3.8**: Support incremental index updates
- **Requirement 3.9**: Respect .gitignore patterns
- **Requirement 12.4**: Validate start_line <= end_line
- **Requirement 12.5**: Validate similarity threshold in [0.0, 1.0]

## Example

See `examples/context_retrieval_example.py` for a complete working example.

## Future Enhancements

- Support for more languages (Java, C++, Go, Rust)
- Semantic code search using embeddings
- Caching for frequently queried snippets
- Parallel indexing for large repositories
- Index persistence to disk
