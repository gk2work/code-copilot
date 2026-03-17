"""Utilities for respecting .gitignore patterns during indexing."""

from pathlib import Path
from typing import List, Set
import re


def parse_gitignore(gitignore_path: str) -> List[str]:
    """
    Parse .gitignore file and return list of patterns.
    
    Args:
        gitignore_path: Path to .gitignore file
    
    Returns:
        List of gitignore patterns
    """
    patterns = []
    
    try:
        with open(gitignore_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if line and not line.startswith('#'):
                    patterns.append(line)
    except (IOError, UnicodeDecodeError):
        # If .gitignore can't be read, return empty list
        pass
    
    return patterns


def gitignore_pattern_to_regex(pattern: str) -> str:
    """
    Convert gitignore pattern to regex pattern.
    
    Simplified implementation that handles common cases:
    - * matches any characters except /
    - ** matches any characters including /
    - ? matches single character
    - / at start means root directory
    - / at end means directory only
    
    Args:
        pattern: Gitignore pattern
    
    Returns:
        Regex pattern string
    """
    # Remove trailing slash (directory marker)
    is_dir_only = pattern.endswith('/')
    if is_dir_only:
        pattern = pattern[:-1]
    
    # Escape special regex characters except *, ?, /
    pattern = re.escape(pattern)
    
    # Replace escaped wildcards with regex equivalents
    pattern = pattern.replace(r'\*\*', '<<<DOUBLESTAR>>>')
    pattern = pattern.replace(r'\*', '[^/]*')
    pattern = pattern.replace('<<<DOUBLESTAR>>>', '.*')
    pattern = pattern.replace(r'\?', '.')
    
    # Handle leading slash (root directory)
    if pattern.startswith(r'\/'):
        pattern = '^' + pattern[2:]
    else:
        # Pattern can match anywhere in path
        pattern = '(^|/)' + pattern
    
    # Add end anchor
    if is_dir_only:
        pattern = pattern + '(/|$)'
    else:
        pattern = pattern + '($|/)'
    
    return pattern


def should_ignore(file_path: str, patterns: List[str], repo_root: str) -> bool:
    """
    Check if a file should be ignored based on gitignore patterns.
    
    Args:
        file_path: Absolute path to file
        patterns: List of gitignore patterns
        repo_root: Repository root path
    
    Returns:
        True if file should be ignored, False otherwise
    """
    # Get relative path from repo root
    try:
        rel_path = str(Path(file_path).relative_to(repo_root))
    except ValueError:
        # File is not under repo root
        return False
    
    # Check against each pattern
    for pattern in patterns:
        regex = gitignore_pattern_to_regex(pattern)
        if re.search(regex, rel_path):
            return True
    
    return False


def get_ignored_patterns(repo_path: str) -> List[str]:
    """
    Get gitignore patterns from repository.
    
    Args:
        repo_path: Path to repository root
    
    Returns:
        List of gitignore patterns
    """
    gitignore_path = Path(repo_path) / '.gitignore'
    
    if gitignore_path.exists():
        return parse_gitignore(str(gitignore_path))
    
    return []
