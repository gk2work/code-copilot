"""Tests for data collection functionality."""

import pytest
from hypothesis import given, strategies as st, settings, assume
from unittest.mock import patch, MagicMock
from datasets import Dataset
from data_module.data_collection import collect_data


class TestDataCollection:
    """Tests for data collection from The Stack."""
    
    def test_collect_data_invalid_languages(self):
        """Test data collection with invalid languages."""
        # Empty list
        with pytest.raises(ValueError):
            collect_data([])
        
        # Unsupported language
        with pytest.raises(ValueError):
            collect_data(["ruby"])
    
    def test_collect_data_valid_languages(self):
        """Test data collection validates supported languages."""
        # This test just validates the function accepts valid languages
        # We don't actually download data in unit tests
        supported = ["python", "typescript", "javascript", "java", "cpp"]
        
        # Verify no exception is raised for validation
        try:
            # We'll catch the actual download error since we're not connected
            collect_data(supported, num_samples=1)
        except RuntimeError:
            # Expected - can't actually download in test environment
            pass
        except ValueError as e:
            # Should not raise ValueError for supported languages
            pytest.fail(f"Unexpected ValueError: {e}")


class TestLanguageFilteringProperty:
    """Property-based tests for language filtering correctness.
    
    **Validates: Requirement 1.2**
    """
    
    @given(
        languages=st.lists(
            st.sampled_from(["python", "typescript", "javascript", "java", "cpp"]),
            min_size=1,
            max_size=5,
            unique=True
        ),
        num_samples=st.integers(min_value=1, max_value=10)
    )
    @settings(max_examples=50, deadline=None)
    def test_language_filtering_correctness(self, languages, num_samples):
        """
        Property 2: Language Filtering Correctness
        
        **Validates: Requirement 1.2**
        
        For any collection of code files and specified language set, 
        filtering should return only files in the specified languages.
        
        This property ensures that the collect_data() function correctly 
        filters code files by the specified programming languages.
        """
        # Map language names to The Stack dataset language identifiers
        language_map = {
            "python": "Python",
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "java": "Java",
            "cpp": "C++"
        }
        
        # Create mock datasets for each language
        mock_datasets = {}
        for lang in languages:
            stack_lang = language_map[lang]
            # Create a mock dataset with language field
            mock_data = {
                "content": [f"# {stack_lang} code {i}" for i in range(num_samples)],
                "language": [stack_lang.lower() for _ in range(num_samples)]
            }
            mock_datasets[stack_lang.lower()] = Dataset.from_dict(mock_data)
        
        # Mock load_dataset to return our mock datasets
        def mock_load_dataset(dataset_name, data_dir, split, streaming=False):
            # Extract language from data_dir (e.g., "data/python" -> "python")
            lang_name = data_dir.split("/")[-1]
            
            if lang_name in mock_datasets:
                return mock_datasets[lang_name]
            else:
                raise ValueError(f"Language {lang_name} not found")
        
        with patch('data_module.data_collection.load_dataset', side_effect=mock_load_dataset):
            # Call collect_data with the specified languages
            result = collect_data(languages, num_samples=num_samples)
            
            # Verify the result is a Dataset
            assert isinstance(result, Dataset), "Result should be a Dataset"
            
            # Verify all returned files are from the specified languages
            expected_languages = {language_map[lang].lower() for lang in languages}
            
            for item in result:
                actual_language = item.get("language")
                assert actual_language in expected_languages, (
                    f"Found file with language '{actual_language}' "
                    f"but only {expected_languages} were requested"
                )
            
            # Verify we got data (at least some samples)
            assert len(result) > 0, "Should return at least some samples"
