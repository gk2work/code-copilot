"""Fill-in-the-Middle transformation for code completion training."""

import random
from typing import Optional
from .data_models import FIMExample


def apply_fim_transform(
    code: str,
    language: str = "python",
    cursor_ratio: Optional[float] = None,
    file_path: Optional[str] = None
) -> FIMExample:
    """
    Transform complete code into Fill-in-the-Middle format by splitting at cursor position.

    Args:
        code: Complete code snippet
        language: Programming language of the code
        cursor_ratio: Position to split (0.0-1.0), random if None
        file_path: Optional file path for tracking

    Returns:
        FIMExample with prefix, middle, suffix

    Preconditions:
        - code is non-empty string
        - cursor_ratio is None or in range [0.1, 0.9]

    Postconditions:
        - Returns FIMExample where prefix + middle + suffix == code
        - middle is non-empty (at least 1 character)
        - Split occurs at character boundary
    """
    if not code:
        raise ValueError("Code must be non-empty")
    
    # Determine split position
    if cursor_ratio is None:
        # Random split between 10% and 90%
        cursor_ratio = random.uniform(0.1, 0.9)
    else:
        if not (0.1 <= cursor_ratio <= 0.9):
            raise ValueError("cursor_ratio must be between 0.1 and 0.9")
    
    code_length = len(code)
    split_pos = int(code_length * cursor_ratio)
    
    # Ensure we don't split at the very beginning or end
    split_pos = max(1, min(split_pos, code_length - 1))
    
    # Calculate middle length (at least 10% of remaining code, but at least 1 char)
    min_middle_length = max(1, int((code_length - split_pos) * 0.1))
    max_middle_end = code_length - 1  # Leave at least 1 char for suffix
    
    # Ensure we have enough space for middle and suffix
    if split_pos + min_middle_length >= code_length:
        # Adjust split position to ensure we have room for middle and suffix
        split_pos = max(1, code_length - min_middle_length - 1)
    
    middle_end = min(split_pos + min_middle_length, max_middle_end)
    
    # Ensure middle_end is at least split_pos + 1
    if middle_end <= split_pos:
        middle_end = min(split_pos + 1, code_length - 1)
    
    # Extract components
    prefix = code[:split_pos]
    middle = code[split_pos:middle_end]
    suffix = code[middle_end:]
    
    # Ensure all components are non-empty
    if not prefix:
        prefix = code[0]
        middle = code[1:middle_end]
    
    if not middle:
        middle = code[split_pos]
        suffix = code[split_pos + 1:]
    
    if not suffix:
        # Take last character from middle for suffix
        suffix = middle[-1]
        middle = middle[:-1]
        if not middle:
            # If middle becomes empty, take from prefix
            middle = prefix[-1]
            prefix = prefix[:-1]
            if not prefix:
                raise ValueError("Code is too short to create valid FIM example")
    
    # Validate round-trip
    reconstructed = prefix + middle + suffix
    if reconstructed != code:
        raise ValueError(f"FIM transformation failed: round-trip mismatch")
    
    return FIMExample(
        prefix=prefix,
        middle=middle,
        suffix=suffix,
        language=language,
        file_path=file_path
    )
