"""Example usage of Context Retrieval Module."""

from context_retrieval import (
    build_repository_index,
    retrieve_similar_snippets,
    update_index
)


def main():
    """Demonstrate context retrieval functionality."""
    
    # Example 1: Build repository index
    print("=" * 60)
    print("Example 1: Building Repository Index")
    print("=" * 60)
    
    # Build index from current repository
    repo_path = "."
    print(f"Building index from repository: {repo_path}")
    
    index = build_repository_index(repo_path, respect_gitignore=True)
    
    print(f"✓ Index built successfully!")
    print(f"  - Total snippets indexed: {len(index.snippets)}")
    print(f"  - Files indexed: {len(index.file_to_indices)}")
    print(f"  - Feature matrix shape: {index.feature_matrix.shape}")
    
    # Example 2: Retrieve similar code snippets
    print("\n" + "=" * 60)
    print("Example 2: Retrieving Similar Code Snippets")
    print("=" * 60)
    
    # Query with a code snippet
    query_code = """
def calculate_sum(numbers):
    total = 0
    for num in numbers:
        total += num
    return total
"""
    
    print(f"Query code:\n{query_code}")
    
    # Retrieve top 3 similar snippets
    similar_snippets = retrieve_similar_snippets(
        query=query_code,
        index=index,
        top_k=3,
        min_similarity=0.1
    )
    
    print(f"\n✓ Found {len(similar_snippets)} similar snippets:")
    
    for i, snippet in enumerate(similar_snippets, 1):
        print(f"\n  Snippet {i}:")
        print(f"    File: {snippet.file_path}")
        print(f"    Lines: {snippet.start_line}-{snippet.end_line}")
        print(f"    Type: {snippet.snippet_type}")
        print(f"    Preview: {snippet.content[:100]}...")
    
    # Example 3: Incremental index update
    print("\n" + "=" * 60)
    print("Example 3: Incremental Index Update")
    print("=" * 60)
    
    # Simulate updating a file
    test_file = "context_retrieval/__init__.py"
    print(f"Updating index for file: {test_file}")
    
    updated_index = update_index(index, test_file)
    
    print(f"✓ Index updated successfully!")
    print(f"  - Total snippets after update: {len(updated_index.snippets)}")
    
    # Example 4: Query with different similarity thresholds
    print("\n" + "=" * 60)
    print("Example 4: Similarity Threshold Comparison")
    print("=" * 60)
    
    query_code = "def process_data(data):\n    return data"
    
    for threshold in [0.0, 0.2, 0.5]:
        results = retrieve_similar_snippets(
            query=query_code,
            index=index,
            top_k=10,
            min_similarity=threshold
        )
        print(f"  Threshold {threshold:.1f}: {len(results)} snippets found")
    
    print("\n" + "=" * 60)
    print("Examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
