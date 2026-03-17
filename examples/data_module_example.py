"""Example usage of the Data Module."""

from data_module import apply_fim_transform, FIMExample


def example_fim_transform():
    """Demonstrate FIM transformation."""
    print("=== FIM Transformation Example ===\n")
    
    # Example Python code
    code = """def calculate_sum(numbers):
    total = 0
    for num in numbers:
        total += num
    return total"""
    
    print("Original code:")
    print(code)
    print()
    
    # Apply FIM transformation
    fim_example = apply_fim_transform(code, language="python", cursor_ratio=0.5)
    
    print("FIM Components:")
    print(f"Prefix: {repr(fim_example.prefix)}")
    print(f"Middle: {repr(fim_example.middle)}")
    print(f"Suffix: {repr(fim_example.suffix)}")
    print()
    
    # Show FIM prompt format
    print("FIM Prompt:")
    print(fim_example.to_prompt())
    print()
    
    # Verify round-trip
    reconstructed = fim_example.prefix + fim_example.middle + fim_example.suffix
    print(f"Round-trip successful: {reconstructed == code}")
    print()


def example_multiple_transforms():
    """Demonstrate multiple FIM transformations with different ratios."""
    print("=== Multiple FIM Transformations ===\n")
    
    code = "const greeting = 'Hello, World!';"
    
    for ratio in [0.2, 0.5, 0.8]:
        fim = apply_fim_transform(code, language="javascript", cursor_ratio=ratio)
        print(f"Ratio {ratio}:")
        print(f"  Prefix: {repr(fim.prefix)}")
        print(f"  Middle: {repr(fim.middle)}")
        print(f"  Suffix: {repr(fim.suffix)}")
        print()


if __name__ == "__main__":
    example_fim_transform()
    example_multiple_transforms()
