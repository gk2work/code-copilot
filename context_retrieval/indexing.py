"""Repository indexing using TF-IDF for code similarity search."""

from dataclasses import dataclass
from typing import List, Dict, Optional
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import numpy as np

from context_retrieval.snippet_extraction import extract_snippets, CodeSnippet
from context_retrieval.gitignore import get_ignored_patterns, should_ignore


@dataclass
class RepositoryIndex:
    """Repository index with TF-IDF features for similarity search."""
    vectorizer: TfidfVectorizer
    feature_matrix: csr_matrix  # Sparse matrix of TF-IDF features
    snippets: List[CodeSnippet]
    file_to_indices: Dict[str, List[int]]  # Map file paths to snippet indices


def code_tokenizer(text: str) -> List[str]:
    """
    Code-specific tokenizer that preserves identifiers and operators.
    
    This tokenizer:
    - Preserves camelCase and snake_case identifiers
    - Keeps operators as separate tokens
    - Splits on whitespace and common delimiters
    - Preserves meaningful code structure
    
    Args:
        text: Code text to tokenize
    
    Returns:
        List of tokens
    """
    # Pattern to match:
    # - Identifiers (alphanumeric + underscore)
    # - Operators (single or multi-character)
    # - Numbers
    pattern = r'\w+|[<>=!]+|[+\-*/%&|^~]|[(){}\[\];:,.]'
    tokens = re.findall(pattern, text.lower())
    return tokens


def build_repository_index(
    repo_path: str,
    file_patterns: Optional[List[str]] = None,
    respect_gitignore: bool = True
) -> RepositoryIndex:
    """
    Build TF-IDF index from repository files.
    
    Args:
        repo_path: Path to repository root
        file_patterns: Optional list of file patterns to include (e.g., ['*.py', '*.js'])
        respect_gitignore: Whether to respect .gitignore patterns (default: True)
    
    Returns:
        RepositoryIndex with TF-IDF features and snippet metadata
    
    Preconditions:
        - repo_path is a valid directory path
        - Directory contains at least 1 code file
    
    Postconditions:
        - Returns RepositoryIndex with TF-IDF features
        - All code files are indexed
        - Index is ready for similarity queries
        - feature_matrix dimensions match len(snippets)
        - All file_path references in snippets exist in file_to_indices
    """
    repo_path_obj = Path(repo_path)
    
    if not repo_path_obj.exists() or not repo_path_obj.is_dir():
        raise ValueError(f"Invalid repository path: {repo_path}")
    
    # Get gitignore patterns if requested
    gitignore_patterns = []
    if respect_gitignore:
        gitignore_patterns = get_ignored_patterns(repo_path)
    
    # Collect all code files
    supported_extensions = {'.py', '.js', '.ts', '.tsx'}
    code_files = []
    
    for ext in supported_extensions:
        for file_path in repo_path_obj.rglob(f'*{ext}'):
            # Check if file should be ignored
            if respect_gitignore and should_ignore(str(file_path), gitignore_patterns, repo_path):
                continue
            code_files.append(file_path)
    
    # Extract snippets from all files
    all_snippets = []
    for file_path in code_files:
        try:
            snippets = extract_snippets(str(file_path))
            all_snippets.extend(snippets)
        except Exception:
            # Skip files that can't be parsed
            continue
    
    if not all_snippets:
        # Return empty index if no snippets found
        vectorizer = TfidfVectorizer(
            tokenizer=code_tokenizer,
            max_features=5000,
            ngram_range=(1, 2),
            lowercase=True
        )
        empty_matrix = csr_matrix((0, 0))
        return RepositoryIndex(
            vectorizer=vectorizer,
            feature_matrix=empty_matrix,
            snippets=[],
            file_to_indices={}
        )
    
    # Build TF-IDF vectorizer with code-specific tokenization
    vectorizer = TfidfVectorizer(
        tokenizer=code_tokenizer,
        max_features=5000,
        ngram_range=(1, 2),
        lowercase=True
    )
    
    # Extract text from snippets
    texts = [snippet.content for snippet in all_snippets]
    
    # Compute TF-IDF features (sparse matrix for memory efficiency)
    feature_matrix = vectorizer.fit_transform(texts)
    
    # Build file-to-indices mapping
    file_to_indices: Dict[str, List[int]] = {}
    for i, snippet in enumerate(all_snippets):
        if snippet.file_path not in file_to_indices:
            file_to_indices[snippet.file_path] = []
        file_to_indices[snippet.file_path].append(i)
    
    return RepositoryIndex(
        vectorizer=vectorizer,
        feature_matrix=feature_matrix,
        snippets=all_snippets,
        file_to_indices=file_to_indices
    )


def retrieve_similar_snippets(
    query: str,
    index: RepositoryIndex,
    top_k: int = 5,
    min_similarity: float = 0.3
) -> List[CodeSnippet]:
    """
    Retrieve most similar code snippets from repository index using cosine similarity.
    
    Args:
        query: Code snippet to find similar examples for
        index: Pre-built repository index
        top_k: Maximum number of results
        min_similarity: Minimum cosine similarity threshold (0.0 to 1.0)
    
    Returns:
        List of similar code snippets, sorted by similarity (descending)
    
    Preconditions:
        - query is non-empty string
        - index is built and contains at least 1 snippet
        - top_k is positive integer
        - min_similarity is in range [0.0, 1.0]
    
    Postconditions:
        - Returns list of length <= min(top_k, num_snippets_above_threshold)
        - All returned snippets have similarity >= min_similarity
        - Results are sorted by similarity in descending order
        - No duplicate snippets in results
        - If no snippets meet threshold, returns empty list
    """
    if not query or not query.strip():
        return []
    
    if not index.snippets:
        return []
    
    # Validate min_similarity
    if not (0.0 <= min_similarity <= 1.0):
        raise ValueError(f"min_similarity must be between 0.0 and 1.0, got {min_similarity}")
    
    # Transform query to TF-IDF features
    query_vector = index.vectorizer.transform([query])
    
    # Compute cosine similarity with all snippets
    # cosine_similarity = dot(query, snippet) / (||query|| * ||snippet||)
    # Since TF-IDF vectors are already normalized, we can use dot product
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(query_vector, index.feature_matrix).flatten()
    
    # Filter by minimum similarity threshold
    valid_indices = np.where(similarities >= min_similarity)[0]
    
    if len(valid_indices) == 0:
        return []
    
    # Get similarities for valid indices
    valid_similarities = similarities[valid_indices]
    
    # Sort by similarity in descending order
    sorted_order = np.argsort(-valid_similarities)
    
    # Take top-k results
    top_indices = valid_indices[sorted_order[:top_k]]
    
    # Return corresponding snippets
    results = [index.snippets[i] for i in top_indices]
    
    return results



def update_index(
    index: RepositoryIndex,
    file_path: str,
    content: Optional[str] = None
) -> RepositoryIndex:
    """
    Incrementally update index when a file is modified.
    
    This function removes old snippets from the file and adds new ones,
    then rebuilds the TF-IDF features for the updated snippet set.
    
    Args:
        index: Existing repository index
        file_path: Path to the modified file
        content: Optional new content (if None, reads from file_path)
    
    Returns:
        Updated RepositoryIndex with new features
    
    Preconditions:
        - index is a valid RepositoryIndex
        - file_path is a valid file path
    
    Postconditions:
        - Old snippets from file_path are removed
        - New snippets from file_path are added
        - TF-IDF features are recomputed
        - file_to_indices mapping is updated
    """
    # Remove old snippets from this file
    if file_path in index.file_to_indices:
        old_indices = set(index.file_to_indices[file_path])
        new_snippets = [s for i, s in enumerate(index.snippets) if i not in old_indices]
    else:
        new_snippets = list(index.snippets)
    
    # Extract new snippets from the file
    try:
        new_file_snippets = extract_snippets(file_path, code=content)
    except Exception:
        # If extraction fails, just remove old snippets
        new_file_snippets = []
    
    # Add new snippets
    new_snippets.extend(new_file_snippets)
    
    if not new_snippets:
        # Return empty index if no snippets
        from scipy.sparse import csr_matrix
        empty_matrix = csr_matrix((0, 0))
        return RepositoryIndex(
            vectorizer=index.vectorizer,
            feature_matrix=empty_matrix,
            snippets=[],
            file_to_indices={}
        )
    
    # Rebuild TF-IDF features
    texts = [snippet.content for snippet in new_snippets]
    
    # Refit the vectorizer with new data
    vectorizer = TfidfVectorizer(
        tokenizer=code_tokenizer,
        max_features=5000,
        ngram_range=(1, 2),
        lowercase=True
    )
    feature_matrix = vectorizer.fit_transform(texts)
    
    # Rebuild file-to-indices mapping
    file_to_indices: Dict[str, List[int]] = {}
    for i, snippet in enumerate(new_snippets):
        if snippet.file_path not in file_to_indices:
            file_to_indices[snippet.file_path] = []
        file_to_indices[snippet.file_path].append(i)
    
    return RepositoryIndex(
        vectorizer=vectorizer,
        feature_matrix=feature_matrix,
        snippets=new_snippets,
        file_to_indices=file_to_indices
    )
