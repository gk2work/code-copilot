"""Data collection from The Stack dataset."""

from typing import List, Optional
from datasets import load_dataset, Dataset


def collect_data(
    languages: List[str],
    num_samples: Optional[int] = None,
    split: str = "train"
) -> Dataset:
    """
    Collect code from The Stack dataset filtered by programming languages.

    Args:
        languages: List of programming languages to filter
            (e.g., ["python", "typescript", "javascript", "java", "cpp"])
        num_samples: Optional limit on number of samples to collect
        split: Dataset split to use (default: "train")

    Returns:
        Dataset containing code files from specified languages

    Preconditions:
        - languages is non-empty list
        - All languages are supported by The Stack dataset

    Postconditions:
        - Returns Dataset with code files
        - All files are from specified languages
    """
    if not languages:
        raise ValueError("languages must be non-empty list")
    
    # Map language names to The Stack dataset language identifiers
    language_map = {
        "python": "Python",
        "typescript": "TypeScript",
        "javascript": "JavaScript",
        "java": "Java",
        "cpp": "C++"
    }
    
    # Validate languages
    for lang in languages:
        if lang not in language_map:
            raise ValueError(f"Unsupported language: {lang}. Supported: {list(language_map.keys())}")
    
    # Convert to The Stack language names
    stack_languages = [language_map[lang] for lang in languages]
    
    # Collect datasets for each language
    datasets = []
    
    for lang in stack_languages:
        try:
            # Load dataset for specific language
            # Note: The Stack dataset structure may vary, adjust data_dir as needed
            if num_samples:
                samples_per_lang = num_samples // len(stack_languages)
                ds = load_dataset(
                    "bigcode/the-stack",
                    data_dir=f"data/{lang.lower()}",
                    split=f"{split}[:{samples_per_lang}]",
                    streaming=False
                )
            else:
                ds = load_dataset(
                    "bigcode/the-stack",
                    data_dir=f"data/{lang.lower()}",
                    split=split,
                    streaming=False
                )
            
            # Add language field
            ds = ds.map(lambda x: {**x, "language": lang.lower()})
            datasets.append(ds)
            
        except Exception as e:
            print(f"Warning: Failed to load {lang} dataset: {e}")
            continue
    
    if not datasets:
        raise RuntimeError("Failed to load any datasets")
    
    # Concatenate all datasets
    from datasets import concatenate_datasets
    combined_dataset = concatenate_datasets(datasets)
    
    # Shuffle the combined dataset
    combined_dataset = combined_dataset.shuffle(seed=42)
    
    return combined_dataset
