"""Code snippet extraction using tree-sitter for parsing."""

from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path
import tree_sitter_python as tspython
import tree_sitter_javascript as tsjavascript
import tree_sitter_typescript as tstypescript
from tree_sitter import Language, Parser, Node


@dataclass
class CodeSnippet:
    """Represents an extracted code snippet."""
    content: str
    file_path: str
    start_line: int
    end_line: int
    snippet_type: str  # "function", "class", "method"


# Language configurations
LANGUAGE_MAP = {
    '.py': Language(tspython.language()),
    '.js': Language(tsjavascript.language()),
    '.ts': Language(tstypescript.language_typescript()),
    '.tsx': Language(tstypescript.language_tsx()),
}

# Node types to extract for each language
EXTRACTABLE_NODES = {
    '.py': {'function_definition', 'class_definition'},
    '.js': {'function_declaration', 'class_declaration', 'method_definition'},
    '.ts': {'function_declaration', 'class_declaration', 'method_definition'},
    '.tsx': {'function_declaration', 'class_declaration', 'method_definition'},
}


def get_language_for_file(file_path: str) -> Optional[Language]:
    """Get tree-sitter language for a file based on extension."""
    path = Path(file_path)
    return LANGUAGE_MAP.get(path.suffix)


def get_extractable_nodes_for_file(file_path: str) -> set:
    """Get extractable node types for a file based on extension."""
    path = Path(file_path)
    return EXTRACTABLE_NODES.get(path.suffix, set())


def extract_snippets(file_path: str, code: Optional[str] = None) -> List[CodeSnippet]:
    """
    Extract code snippets (functions, classes, methods) from a code file.
    
    Args:
        file_path: Path to the code file
        code: Optional code content (if None, reads from file_path)
    
    Returns:
        List of CodeSnippet objects with extracted code
    
    Preconditions:
        - file_path has a supported extension (.py, .js, .ts, .tsx)
        - code is valid parseable code in the target language
    
    Postconditions:
        - All returned snippets have start_line <= end_line
        - All snippets have non-empty content
        - snippet_type is one of: "function", "class", "method"
    """
    # Get language for file
    language = get_language_for_file(file_path)
    if language is None:
        return []
    
    # Read code if not provided
    if code is None:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                code = f.read()
        except (IOError, UnicodeDecodeError):
            return []
    
    # Parse code
    parser = Parser(language)
    tree = parser.parse(bytes(code, 'utf-8'))
    
    # Extract snippets
    snippets = []
    extractable_types = get_extractable_nodes_for_file(file_path)
    
    def visit_node(node: Node):
        """Recursively visit nodes and extract snippets."""
        if node.type in extractable_types:
            # Determine snippet type
            if 'function' in node.type:
                snippet_type = 'function'
            elif 'class' in node.type:
                snippet_type = 'class'
            elif 'method' in node.type:
                snippet_type = 'method'
            else:
                snippet_type = 'function'  # default
            
            # Extract snippet content
            start_byte = node.start_byte
            end_byte = node.end_byte
            content = code[start_byte:end_byte]
            
            # Get line numbers (tree-sitter uses 0-indexed lines, we use 1-indexed)
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            
            # Create snippet
            snippet = CodeSnippet(
                content=content,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                snippet_type=snippet_type
            )
            snippets.append(snippet)
        
        # Visit children
        for child in node.children:
            visit_node(child)
    
    visit_node(tree.root_node)
    
    return snippets
