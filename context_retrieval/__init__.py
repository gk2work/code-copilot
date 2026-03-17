"""Context Retrieval Module for repository-level code indexing."""

from context_retrieval.snippet_extraction import CodeSnippet, extract_snippets
from context_retrieval.indexing import (
    RepositoryIndex,
    build_repository_index,
    retrieve_similar_snippets,
    update_index,
    code_tokenizer
)
from context_retrieval.gitignore import (
    get_ignored_patterns,
    should_ignore,
    parse_gitignore
)

__all__ = [
    'CodeSnippet',
    'extract_snippets',
    'RepositoryIndex',
    'build_repository_index',
    'retrieve_similar_snippets',
    'update_index',
    'code_tokenizer',
    'get_ignored_patterns',
    'should_ignore',
    'parse_gitignore',
]
