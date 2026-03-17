"""Complete data pipeline example demonstrating all Data Module components."""

from datasets import Dataset
from data_module import (
    apply_fim_transform,
    FIMExample,
    tokenize_dataset,
    create_dataloaders
)


def create_sample_dataset():
    """Create a small sample dataset for demonstration."""
    code_samples = [
        "def add(a, b):\n    return a + b",
        "function multiply(x, y) {\n    return x * y;\n}",
        "class Calculator:\n    def subtract(self, a, b):\n        return a - b",
        "const divide = (a, b) => a / b;",
        "public int square(int n) {\n    return n * n;\n}"
    ]
    
    languages = ["python", "javascript", "python", "javascript", "java"]
    
    return code_samples, languages


def demonstrate_fim_pipeline():
    """Demonstrate FIM transformation pipeline."""
    print("=== FIM Transformation Pipeline ===\n")
    
    code_samples, languages = create_sample_dataset()
    
    # Apply FIM transformation to all samples
    fim_examples = []
    for code, lang in zip(code_samples, languages):
        fim = apply_fim_transform(code, language=lang)
        fim_examples.append(fim)
        
        print(f"Language: {lang}")
        print(f"Original length: {len(code)} chars")
        print(f"Prefix length: {len(fim.prefix)} chars")
        print(f"Middle length: {len(fim.middle)} chars")
        print(f"Suffix length: {len(fim.suffix)} chars")
        print(f"Valid: {fim.validate()}")
        print()
    
    return fim_examples


def demonstrate_tokenization_pipeline():
    """Demonstrate tokenization pipeline (mock)."""
    print("=== Tokenization Pipeline (Mock) ===\n")
    
    # Create a mock dataset with FIM-formatted text
    fim_texts = [
        "<fim_prefix>def add(a, b):<fim_suffix>return a + b<fim_middle>\n    ",
        "<fim_prefix>function multiply(x, y) {<fim_suffix>}<fim_middle>\n    return x * y;\n",
    ]
    
    dataset = Dataset.from_dict({"text": fim_texts})
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample text: {dataset[0]['text'][:50]}...")
    print()
    
    print("Note: Actual tokenization requires DeepSeek tokenizer")
    print("Install with: pip install transformers")
    print()


if __name__ == "__main__":
    # Run demonstrations
    fim_examples = demonstrate_fim_pipeline()
    demonstrate_tokenization_pipeline()
    
    print("=== Summary ===")
    print(f"Total FIM examples created: {len(fim_examples)}")
    print(f"All examples valid: {all(ex.validate() for ex in fim_examples)}")
