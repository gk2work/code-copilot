"""Data models for the Data Module."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FIMExample:
    """Fill-in-the-Middle example for code completion training."""
    
    prefix: str          # Code before cursor
    middle: str          # Code to predict (ground truth)
    suffix: str          # Code after cursor
    language: str        # Programming language
    file_path: Optional[str] = None

    def to_prompt(self) -> str:
        """Format as FIM prompt for model input."""
        return f"<fim_prefix>{self.prefix}<fim_suffix>{self.suffix}<fim_middle>"
    
    def validate(self) -> bool:
        """Validate FIM example integrity."""
        # Ensure all components are non-empty
        if not self.prefix or not self.middle or not self.suffix:
            return False
        
        # Ensure language is supported
        supported_languages = ["python", "typescript", "javascript", "java", "cpp"]
        if self.language not in supported_languages:
            return False
        
        return True
