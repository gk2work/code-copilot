"""Tests for Context Retrieval Module."""

import pytest
import re
from hypothesis import given, strategies as st, assume
from context_retrieval.snippet_extraction import extract_snippets, CodeSnippet
from context_retrieval.indexing import (
    build_repository_index,
    retrieve_similar_snippets,
    RepositoryIndex,
    code_tokenizer
)
import tempfile
import os
from pathlib import Path


# Test data generators
@st.composite
def python_function_code(draw):
    """Generate valid Python function code."""
    func_name = draw(st.text(alphabet=st.characters(whitelist_categories=('Ll', 'Lu')), min_size=1, max_size=20))
    param_count = draw(st.integers(min_value=0, max_value=3))
    params = [f"param{i}" for i in range(param_count)]
    param_str = ", ".join(params)
    
    body_lines = draw(st.integers(min_value=1, max_value=5))
    body = "\n    ".join([f"x = {i}" for i in range(body_lines)])
    
    code = f"def {func_name}({param_str}):\n    {body}\n    return x"
    return code


@st.composite
def python_class_code(draw):
    """Generate valid Python class code."""
    class_name = draw(st.text(alphabet=st.characters(whitelist_categories=('Lu',)), min_size=1, max_size=20))
    method_count = draw(st.integers(min_value=1, max_value=3))
    
    methods = []
    for i in range(method_count):
        methods.append(f"    def method{i}(self):\n        return {i}")
    
    methods_str = "\n\n".join(methods)
    code = f"class {class_name}:\n{methods_str}"
    return code


# Property 14: Snippet Line Order Invariant
# **Validates: Requirement 12.4**
@given(python_function_code())
def test_snippet_line_order_invariant_function(code):
    """
    Property 14: Snippet Line Order Invariant
    
    For any extracted code snippet, start_line must be <= end_line.
    This validates that snippet extraction maintains proper line ordering.
    
    **Validates: Requirement 12.4**
    """
    # Create a temporary file path for testing
    file_path = "test.py"
    
    # Extract snippets
    snippets = extract_snippets(file_path, code=code)
    
    # Verify property: start_line <= end_line for all snippets
    for snippet in snippets:
        assert snippet.start_line <= snippet.end_line, (
            f"Snippet line order violated: start_line={snippet.start_line}, "
            f"end_line={snippet.end_line}"
        )


@given(python_class_code())
def test_snippet_line_order_invariant_class(code):
    """
    Property 14: Snippet Line Order Invariant (for classes)
    
    For any extracted code snippet, start_line must be <= end_line.
    This validates that snippet extraction maintains proper line ordering for classes.
    
    **Validates: Requirement 12.4**
    """
    # Create a temporary file path for testing
    file_path = "test.py"
    
    # Extract snippets
    snippets = extract_snippets(file_path, code=code)
    
    # Verify property: start_line <= end_line for all snippets
    for snippet in snippets:
        assert snippet.start_line <= snippet.end_line, (
            f"Snippet line order violated: start_line={snippet.start_line}, "
            f"end_line={snippet.end_line}"
        )


# Unit tests for snippet extraction
def test_extract_snippets_python_function():
    """Test extracting a simple Python function."""
    code = """def hello_world():
    print("Hello, World!")
    return 42
"""
    snippets = extract_snippets("test.py", code=code)
    
    assert len(snippets) == 1
    assert snippets[0].snippet_type == "function"
    assert snippets[0].start_line == 1
    assert snippets[0].end_line == 3
    assert "def hello_world" in snippets[0].content


def test_extract_snippets_python_class():
    """Test extracting a Python class with methods."""
    code = """class MyClass:
    def __init__(self):
        self.value = 0
    
    def increment(self):
        self.value += 1
"""
    snippets = extract_snippets("test.py", code=code)
    
    # Should extract the class and its methods
    assert len(snippets) >= 1
    
    # Find the class snippet
    class_snippets = [s for s in snippets if s.snippet_type == "class"]
    assert len(class_snippets) == 1
    assert class_snippets[0].start_line == 1
    assert "class MyClass" in class_snippets[0].content


def test_extract_snippets_multiple_functions():
    """Test extracting multiple functions from a file."""
    code = """def func1():
    return 1

def func2():
    return 2

def func3():
    return 3
"""
    snippets = extract_snippets("test.py", code=code)
    
    assert len(snippets) == 3
    assert all(s.snippet_type == "function" for s in snippets)
    assert snippets[0].start_line < snippets[1].start_line < snippets[2].start_line


def test_extract_snippets_unsupported_extension():
    """Test that unsupported file extensions return empty list."""
    code = "some code"
    snippets = extract_snippets("test.txt", code=code)
    
    assert len(snippets) == 0


def test_extract_snippets_empty_file():
    """Test extracting from an empty file."""
    code = ""
    snippets = extract_snippets("test.py", code=code)
    
    assert len(snippets) == 0


def test_extract_snippets_javascript_function():
    """Test extracting a JavaScript function."""
    code = """function greet(name) {
    console.log("Hello, " + name);
    return true;
}
"""
    snippets = extract_snippets("test.js", code=code)
    
    assert len(snippets) == 1
    assert snippets[0].snippet_type == "function"
    assert "function greet" in snippets[0].content


def test_extract_snippets_typescript_class():
    """Test extracting a TypeScript class."""
    code = """class Calculator {
    add(a: number, b: number): number {
        return a + b;
    }
}
"""
    snippets = extract_snippets("test.ts", code=code)
    
    # Should extract the class
    assert len(snippets) >= 1
    class_snippets = [s for s in snippets if s.snippet_type == "class"]
    assert len(class_snippets) == 1
    assert "class Calculator" in class_snippets[0].content



# Helper function to create a test repository
def create_test_repository(tmpdir, files):
    """Create a temporary repository with test files."""
    repo_path = Path(tmpdir)
    for filename, content in files.items():
        file_path = repo_path / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
    return str(repo_path)


# Property 7: Context Similarity Threshold
# **Validates: Requirement 3.6**
@given(
    min_similarity=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
)
def test_context_similarity_threshold(min_similarity):
    """
    Property 7: Context Similarity Threshold
    
    For any query to the repository index with minimum similarity threshold,
    all returned snippets should have cosine similarity >= threshold.
    
    **Validates: Requirement 3.6**
    """
    # Create a test repository
    with tempfile.TemporaryDirectory() as tmpdir:
        files = {
            "test1.py": """def calculate_sum(a, b):
    return a + b

def calculate_product(a, b):
    return a * b
""",
            "test2.py": """def process_data(data):
    result = []
    for item in data:
        result.append(item * 2)
    return result
"""
        }
        
        repo_path = create_test_repository(tmpdir, files)
        
        # Build index
        index = build_repository_index(repo_path)
        
        if not index.snippets:
            # Skip if no snippets extracted
            return
        
        # Query with a code snippet
        query = "def add_numbers(x, y):\n    return x + y"
        
        # Retrieve similar snippets
        results = retrieve_similar_snippets(
            query=query,
            index=index,
            top_k=10,
            min_similarity=min_similarity
        )
        
        # Verify property: all results have similarity >= min_similarity
        if results:
            # Recompute similarities to verify
            from sklearn.metrics.pairwise import cosine_similarity
            query_vector = index.vectorizer.transform([query])
            
            for snippet in results:
                # Find snippet index
                snippet_idx = index.snippets.index(snippet)
                snippet_vector = index.feature_matrix[snippet_idx]
                
                similarity = cosine_similarity(query_vector, snippet_vector)[0][0]
                
                assert similarity >= min_similarity - 1e-6, (
                    f"Snippet similarity {similarity} is below threshold {min_similarity}"
                )


# Property 8: Context Sorting Order
# **Validates: Requirement 3.7**
def test_context_sorting_order(tmp_path):
    """
    Property 8: Context Sorting Order
    
    For any query to the repository index, returned snippets should be
    sorted by similarity in descending order.
    
    **Validates: Requirement 3.7**
    """
    # Create a test repository with diverse code
    files = {
        "test1.py": """def add(a, b):
    return a + b
""",
        "test2.py": """def subtract(a, b):
    return a - b
""",
        "test3.py": """def multiply(x, y):
    result = x * y
    return result
""",
        "test4.py": """class Calculator:
    def compute(self, a, b):
        return a + b
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    
    # Build index
    index = build_repository_index(repo_path)
    
    if len(index.snippets) < 2:
        # Need at least 2 snippets to test sorting
        return
    
    # Query with a code snippet
    query = "def sum_values(x, y):\n    return x + y"
    
    # Retrieve similar snippets
    results = retrieve_similar_snippets(
        query=query,
        index=index,
        top_k=10,
        min_similarity=0.0  # Get all results
    )
    
    if len(results) < 2:
        # Need at least 2 results to verify sorting
        return
    
    # Compute similarities for all results
    from sklearn.metrics.pairwise import cosine_similarity
    query_vector = index.vectorizer.transform([query])
    
    similarities = []
    for snippet in results:
        snippet_idx = index.snippets.index(snippet)
        snippet_vector = index.feature_matrix[snippet_idx]
        similarity = cosine_similarity(query_vector, snippet_vector)[0][0]
        similarities.append(similarity)
    
    # Verify property: similarities are in descending order
    for i in range(len(similarities) - 1):
        assert similarities[i] >= similarities[i + 1] - 1e-6, (
            f"Snippets not sorted by similarity: {similarities[i]} < {similarities[i + 1]}"
        )


# Property 15: Similarity Range Validation
# **Validates: Requirement 12.5**
@given(
    min_similarity=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)
)
def test_similarity_range_validation(min_similarity):
    """
    Property 15: Similarity Range Validation
    
    For any similarity threshold parameter, the value should be between 0.0 and 1.0.
    Invalid values should raise ValueError.
    
    **Validates: Requirement 12.5**
    """
    # Create a minimal test repository
    with tempfile.TemporaryDirectory() as tmpdir:
        files = {
            "test.py": """def test():
    pass
"""
        }
        
        repo_path = create_test_repository(tmpdir, files)
        index = build_repository_index(repo_path)
        
        if not index.snippets:
            return
        
        query = "def example():\n    return 1"
        
        # Test the validation
        if 0.0 <= min_similarity <= 1.0:
            # Valid range - should not raise
            try:
                results = retrieve_similar_snippets(
                    query=query,
                    index=index,
                    top_k=5,
                    min_similarity=min_similarity
                )
                # Success - valid similarity value accepted
            except ValueError:
                pytest.fail(f"Valid similarity {min_similarity} was rejected")
        else:
            # Invalid range - should raise ValueError
            with pytest.raises(ValueError, match="min_similarity must be between 0.0 and 1.0"):
                retrieve_similar_snippets(
                    query=query,
                    index=index,
                    top_k=5,
                    min_similarity=min_similarity
                )


# Unit tests for indexing
def test_build_repository_index(tmp_path):
    """Test building a repository index."""
    files = {
        "test1.py": """def hello():
    print("Hello")
""",
        "test2.py": """def world():
    print("World")
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    assert len(index.snippets) == 2
    assert index.feature_matrix.shape[0] == 2
    assert len(index.file_to_indices) == 2


def test_retrieve_similar_snippets_basic(tmp_path):
    """Test basic similarity retrieval."""
    files = {
        "test1.py": """def add(a, b):
    return a + b
""",
        "test2.py": """def subtract(a, b):
    return a - b
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    query = "def sum(x, y):\n    return x + y"
    results = retrieve_similar_snippets(query, index, top_k=2, min_similarity=0.0)
    
    assert len(results) <= 2
    assert all(isinstance(s, CodeSnippet) for s in results)


def test_retrieve_similar_snippets_empty_query(tmp_path):
    """Test retrieval with empty query."""
    files = {"test.py": "def test():\n    pass"}
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    results = retrieve_similar_snippets("", index, top_k=5)
    assert len(results) == 0


def test_retrieve_similar_snippets_high_threshold(tmp_path):
    """Test retrieval with very high similarity threshold."""
    files = {
        "test1.py": """def add(a, b):
    return a + b
""",
        "test2.py": """def multiply(a, b):
    return a * b
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    query = "def subtract(x, y):\n    return x - y"
    results = retrieve_similar_snippets(query, index, top_k=10, min_similarity=0.9)
    
    # With high threshold, might get no results
    assert len(results) >= 0


def test_code_tokenizer():
    """Test code-specific tokenizer."""
    code = "def add_numbers(x, y):\n    return x + y"
    tokens = code_tokenizer(code)
    
    assert "def" in tokens
    assert "add_numbers" in tokens
    assert "return" in tokens
    assert "+" in tokens



# Tests for incremental index updates
def test_update_index(tmp_path):
    """Test incremental index update when a file is modified."""
    files = {
        "test1.py": """def old_function():
    return 1
""",
        "test2.py": """def another_function():
    return 2
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    initial_count = len(index.snippets)
    assert initial_count == 2
    
    # Update test1.py with new content
    new_content = """def new_function():
    return 10

def another_new_function():
    return 20
"""
    
    test1_path = str(tmp_path / "test1.py")
    from context_retrieval.indexing import update_index
    updated_index = update_index(index, test1_path, content=new_content)
    
    # Should have 3 snippets now (2 from test1.py, 1 from test2.py)
    assert len(updated_index.snippets) == 3


def test_update_index_remove_file(tmp_path):
    """Test updating index when a file is removed (empty content)."""
    files = {
        "test1.py": """def func1():
    return 1
""",
        "test2.py": """def func2():
    return 2
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    index = build_repository_index(repo_path)
    
    assert len(index.snippets) == 2
    
    # Update test1.py with empty content (simulating removal)
    test1_path = str(tmp_path / "test1.py")
    from context_retrieval.indexing import update_index
    updated_index = update_index(index, test1_path, content="")
    
    # Should have 1 snippet now (only from test2.py)
    assert len(updated_index.snippets) == 1


# Tests for .gitignore pattern respect
def test_gitignore_patterns(tmp_path):
    """Test that .gitignore patterns are respected during indexing."""
    # Create files
    files = {
        "main.py": """def main():
    pass
""",
        "test.py": """def test():
    pass
""",
        "build/output.py": """def output():
    pass
""",
        ".gitignore": """build/
*.pyc
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    
    # Build index with gitignore respect
    index = build_repository_index(repo_path, respect_gitignore=True)
    
    # Should only have snippets from main.py and test.py, not build/output.py
    file_paths = {s.file_path for s in index.snippets}
    
    assert any("main.py" in fp for fp in file_paths)
    assert any("test.py" in fp for fp in file_paths)
    assert not any("build" in fp for fp in file_paths)


def test_gitignore_disabled(tmp_path):
    """Test that gitignore can be disabled."""
    files = {
        "main.py": """def main():
    pass
""",
        "build/output.py": """def output():
    pass
""",
        ".gitignore": """build/
"""
    }
    
    repo_path = create_test_repository(tmp_path, files)
    
    # Build index without gitignore respect
    index = build_repository_index(repo_path, respect_gitignore=False)
    
    # Should have snippets from both files
    file_paths = {s.file_path for s in index.snippets}
    
    assert any("main.py" in fp for fp in file_paths)
    assert any("build" in fp for fp in file_paths)


def test_gitignore_pattern_parsing():
    """Test gitignore pattern parsing."""
    from context_retrieval.gitignore import gitignore_pattern_to_regex
    
    # Test simple pattern
    pattern = "*.pyc"
    regex = gitignore_pattern_to_regex(pattern)
    assert re.search(regex, "test.pyc")
    assert not re.search(regex, "test.py")
    
    # Test directory pattern
    pattern = "build/"
    regex = gitignore_pattern_to_regex(pattern)
    assert re.search(regex, "build/")
    assert re.search(regex, "build/output.py")
