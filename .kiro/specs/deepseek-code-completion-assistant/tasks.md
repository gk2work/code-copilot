# Implementation Plan: DeepSeek Code Completion Assistant

## Overview

This implementation plan breaks down the DeepSeek Code Completion Assistant into discrete coding tasks across five core modules: Data Module (training data preparation), Training Module (model fine-tuning), Context Retrieval Module (repository indexing), Model Serving Module (FastAPI inference server), and IDE Extension (VS Code integration). The tasks are ordered to build foundational components first, with property-based tests integrated throughout to validate correctness properties early.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create directory structure: `data_module/`, `training_module/`, `context_retrieval/`, `model_serving/`, `ide_extension/`, `tests/`
  - Create `requirements.txt` with Python dependencies (torch, transformers, peft, bitsandbytes, fastapi, scikit-learn, hypothesis, pytest)
  - Create `package.json` for VS Code extension with TypeScript dependencies
  - Set up virtual environment and install Python dependencies
  - Initialize VS Code extension project structure
  - _Requirements: Dependencies section_

- [x] 2. Implement Data Module core functionality
  - [x] 2.1 Implement FIM transformation function
    - Write `apply_fim_transform()` function that splits code at random position (10%-90%)
    - Ensure prefix, middle, suffix are all non-empty
    - Return FIMExample dataclass with prefix, middle, suffix, language
    - _Requirements: 1.3, 1.4, 1.5, 12.1, 12.2_

  - [x] 2.2 Write property test for FIM round-trip preservation
    - **Property 1: FIM Round-Trip Preservation**
    - **Validates: Requirements 1.5, 12.2**
    - Generate random code snippets and verify prefix + middle + suffix = original

  - [x] 2.3 Write property test for FIM split position bounds
    - **Property 3: FIM Split Position Bounds**
    - **Validates: Requirement 1.4**
    - Verify split position is between 10% and 90% of code length

  - [x] 2.4 Write property test for non-empty FIM components
    - **Property 19: Non-Empty FIM Components**
    - **Validates: Requirement 12.1**
    - Verify prefix, middle, suffix are all non-empty strings

  - [x] 2.5 Implement data collection from The Stack dataset
    - Write `collect_data()` function to download code from The Stack
    - Filter by programming languages (Python, TypeScript, JavaScript, Java, C++)
    - _Requirements: 1.1, 1.2_

  - [x] 2.6 Write property test for language filtering correctness
    - **Property 2: Language Filtering Correctness**
    - **Validates: Requirement 1.2**
    - Verify filtered files only contain specified languages

  - [x] 2.7 Implement tokenization with DeepSeek tokenizer
    - Write `tokenize_dataset()` function using DeepSeek tokenizer
    - Apply FIM special tokens (<fim_prefix>, <fim_suffix>, <fim_middle>)
    - Implement dynamic padding for memory efficiency
    - _Requirements: 1.6, 1.7_

  - [x] 2.8 Write property test for token length constraint
    - **Property 4: Token Length Constraint**
    - **Validates: Requirements 1.8, 12.3**
    - Verify combined token length does not exceed 2048 tokens

  - [x] 2.9 Implement dataloader creation
    - Write `create_dataloaders()` function with batching and shuffling
    - Apply dynamic padding to minimize memory usage
    - _Requirements: 1.7_

- [x] 3. Checkpoint - Verify Data Module
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Implement Training Module core functionality
  - [x] 4.1 Implement quantized model loading
    - Write `load_quantized_model()` function with 4-bit quantization
    - Configure BitsAndBytesConfig with NF4 quantization and double quantization
    - Verify model loads on correct device (CPU or MPS for Mac)
    - _Requirements: 2.1, 2.2, 6.1, 6.2, 6.3_

  - [x] 4.2 Write property test for memory constraint satisfaction
    - **Property 6: Memory Constraint Satisfaction**
    - **Validates: Requirements 2.9, 8.1, 8.2**
    - Monitor peak memory usage during model loading and verify < 7GB

  - [x] 4.3 Implement LoRA adapter setup
    - Write `setup_lora_adapter()` function to apply LoRA adapters
    - Configure LoraConfig with rank=8, alpha=16, targeting q_proj and v_proj
    - Verify only query and value projection layers are targeted
    - _Requirements: 2.3, 2.4_

  - [x] 4.4 Write property test for LoRA parameter efficiency
    - **Property 5: LoRA Parameter Efficiency**
    - **Validates: Requirement 2.5**
    - Verify trainable parameters < 1% of total parameters

  - [x] 4.5 Implement training loop with memory optimizations
    - Write `train_model()` function with gradient checkpointing
    - Use 8-bit AdamW optimizer for memory efficiency
    - Implement gradient accumulation for effective batch size
    - Log training metrics (loss, perplexity, memory usage)
    - _Requirements: 2.6, 2.7, 11.4_

  - [x] 4.6 Implement adapter weight saving
    - Write `save_adapter()` function to save only LoRA weights
    - Verify saved adapter size is approximately 16MB
    - _Requirements: 2.8_

  - [x] 4.7 Implement error handling for OOM during training
    - Catch OOM exceptions and save checkpoint
    - Log memory usage at failure point
    - Provide recommendations for reducing memory usage
    - _Requirements: 7.1, 7.2_

- [x] 5. Checkpoint - Verify Training Module
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement Context Retrieval Module core functionality
  - [x] 6.1 Implement code snippet extraction
    - Write `extract_snippets()` function to parse code files
    - Use tree-sitter to extract functions, classes, and methods
    - Record file path, start line, end line, and snippet type
    - _Requirements: 3.2, 3.3_

  - [x] 6.2 Write property test for snippet line order invariant
    - **Property 14: Snippet Line Order Invariant**
    - **Validates: Requirement 12.4**
    - Verify start_line <= end_line for all extracted snippets

  - [x] 6.3 Implement TF-IDF index building
    - Write `build_repository_index()` function to create TF-IDF index
    - Use code-specific tokenization preserving identifiers and operators
    - Store index in sparse matrix format for memory efficiency
    - Build file-to-indices mapping
    - _Requirements: 3.1, 3.4, 3.5_

  - [x] 6.4 Implement similarity-based retrieval
    - Write `retrieve_similar_snippets()` function using cosine similarity
    - Filter results by minimum similarity threshold
    - Sort results by similarity in descending order
    - _Requirements: 3.6, 3.7_

  - [x] 6.5 Write property test for context similarity threshold
    - **Property 7: Context Similarity Threshold**
    - **Validates: Requirement 3.6**
    - Verify all returned snippets have similarity >= threshold

  - [x] 6.6 Write property test for context sorting order
    - **Property 8: Context Sorting Order**
    - **Validates: Requirement 3.7**
    - Verify returned snippets are sorted by similarity descending

  - [x] 6.7 Write property test for similarity range validation
    - **Property 15: Similarity Range Validation**
    - **Validates: Requirement 12.5**
    - Verify similarity threshold is between 0.0 and 1.0

  - [x] 6.8 Implement incremental index updates
    - Write `update_index()` function for incremental updates
    - Support updating index when files are modified
    - _Requirements: 3.8_

  - [x] 6.9 Implement .gitignore pattern respect
    - Filter files based on .gitignore patterns during indexing
    - _Requirements: 3.9_

- [x] 7. Checkpoint - Verify Context Retrieval Module
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement Model Serving Module core functionality
  - [x] 8.1 Define Pydantic data models
    - Create CompletionRequest model with validation rules
    - Create CompletionResponse model
    - Create HealthStatus model
    - _Requirements: 4.4, 4.5, 12.6, 12.7, 12.8_

  - [x] 8.2 Write property tests for request validation
    - **Property 16: Cursor Position Validation**
    - **Validates: Requirement 12.6**
    - **Property 17: Temperature Range Validation**
    - **Validates: Requirement 12.7**
    - **Property 18: Max Tokens Range Validation**
    - **Validates: Requirement 12.8**
    - Verify all validation rules are enforced

  - [x] 8.3 Implement FastAPI server initialization
    - Create FastAPI app with startup event handler
    - Load quantized model with LoRA adapter on startup
    - Initialize repository index if context retrieval is enabled
    - Verify model is in evaluation mode
    - _Requirements: 4.1, 6.7_

  - [x] 8.4 Implement prefix and suffix extraction
    - Write `extract_prefix_suffix()` function based on cursor position
    - _Requirements: 4.6_

  - [x] 8.5 Write property test for prefix and suffix extraction
    - **Property 9: Prefix and Suffix Extraction**
    - **Validates: Requirement 4.6**
    - Verify correct splitting at cursor position

  - [x] 8.6 Implement FIM prompt formatting
    - Write `format_fim_prompt()` function to create FIM prompt
    - Include prefix, suffix, and context snippets
    - _Requirements: 4.8_

  - [x] 8.7 Implement completion generation
    - Write `generate_completion()` async function
    - Use temperature 0.2 for deterministic output
    - Stop at first stop token or max token limit
    - _Requirements: 4.9, 4.10_

  - [x] 8.8 Implement completion post-processing
    - Write `postprocess_completion()` function
    - Remove incomplete lines and special tokens
    - _Requirements: 4.11_

  - [x] 8.9 Implement POST /completions endpoint
    - Handle completion requests end-to-end
    - Query context retrieval module for similar snippets
    - Generate completion and return response
    - Include confidence score, latency, and token count
    - _Requirements: 4.2, 4.7, 4.12_

  - [x] 8.10 Write property test for completion latency bound
    - **Property 10: Completion Latency Bound**
    - **Validates: Requirements 4.13, 8.3, 8.4**
    - Verify response latency does not exceed 2000ms

  - [x] 8.11 Implement GET /health endpoint
    - Return model load status and memory usage
    - _Requirements: 4.3, 11.9_

  - [x] 8.12 Implement error handling for generation failures
    - Return empty completion with error message on failure
    - Handle generation timeouts (cancel and return HTTP 504)
    - Handle context retrieval failures gracefully
    - _Requirements: 4.14, 7.3, 7.4, 7.5_

  - [x] 8.13 Implement request rate limiting
    - Limit to 10 requests per second per client
    - _Requirements: 9.7_

  - [x] 8.14 Write property test for request rate limiting
    - **Property 11: Request Rate Limiting**
    - **Validates: Requirements 8.8, 9.7**
    - Verify rate limiting is enforced

  - [x] 8.15 Implement input validation and security
    - Limit input length to 10,000 characters
    - Prevent directory traversal attacks in file paths
    - _Requirements: 9.5, 9.6_

  - [x] 8.16 Write property test for directory traversal prevention
    - **Property 12: Directory Traversal Prevention**
    - **Validates: Requirement 9.5**
    - Verify paths with ../ are rejected

  - [x] 8.17 Write property test for input length limit
    - **Property 13: Input Length Limit**
    - **Validates: Requirement 9.6**
    - Verify input exceeding 10,000 characters is rejected

  - [x] 8.18 Implement logging and monitoring
    - Log request latency for each completion
    - Log peak memory usage periodically
    - Track P50, P95, P99 latency metrics
    - Log warnings when memory exceeds 6GB
    - _Requirements: 11.1, 11.2, 11.3, 11.7, 11.8_

- [x] 9. Checkpoint - Verify Model Serving Module
  - Ensure all tests pass, ask the user if questions arise.

- [x] 10. Implement VS Code Extension core functionality
  - [x] 10.1 Create extension entry point and activation
    - Implement `activate()` function to register extension
    - Implement `deactivate()` function for cleanup
    - _Requirements: 5.1_

  - [x] 10.2 Implement inline completion provider
    - Create DeepSeekCompletionProvider class implementing InlineCompletionItemProvider
    - Implement `provideInlineCompletionItems()` method
    - Capture typing events and cursor position
    - _Requirements: 5.2_

  - [x] 10.3 Implement request debouncing
    - Add 300ms debounce delay before sending requests
    - Cancel pending requests when new typing occurs
    - _Requirements: 5.3_

  - [x] 10.4 Implement HTTP client for server communication
    - Write `requestCompletion()` function using axios
    - Include code content, cursor position, and language in request
    - Set request timeout to 3000ms
    - _Requirements: 5.4, 5.5_

  - [x] 10.5 Implement inline completion display
    - Display server response as inline ghost text
    - Handle Tab key to accept completion
    - Handle Escape key to reject completion
    - _Requirements: 5.6, 5.7, 5.8_

  - [x] 10.6 Implement status bar indicator
    - Create status bar item showing server connection status
    - Display "Server Offline" warning when unreachable
    - _Requirements: 5.9, 5.10_

  - [x] 10.7 Implement configuration options
    - Add settings for server URL, timeout, enabled languages, debounce delay
    - Load configuration on activation
    - _Requirements: 5.11, 10.1, 10.2, 10.3, 10.4_

  - [x] 10.8 Implement error handling and retry logic
    - Handle server connection failures gracefully
    - Retry with exponential backoff
    - Display user-friendly error messages
    - _Requirements: 5.12, 7.6_

  - [x] 10.9 Implement telemetry logging
    - Log completion acceptance rate
    - Log completion rejection rate
    - Log latency metrics
    - _Requirements: 5.13, 11.5, 11.6_

- [x] 11. Checkpoint - Verify VS Code Extension
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Integration and end-to-end wiring
  - [x] 12.1 Create main training script
    - Wire together data collection, FIM transformation, tokenization, and training
    - Add command-line arguments for configuration
    - Save trained adapter to specified output path
    - _Requirements: All Training Module requirements_

  - [x] 12.2 Create main server script
    - Wire together model loading, context retrieval, and FastAPI server
    - Add command-line arguments for model path, adapter path, port
    - Start uvicorn server with async support
    - _Requirements: All Model Serving Module requirements_

  - [x] 12.3 Package VS Code extension
    - Create extension manifest (package.json) with metadata
    - Configure extension activation events
    - Add extension commands and configuration schema
    - Build extension with esbuild
    - _Requirements: All IDE Extension requirements_

  - [x] 12.4 Create configuration files
    - Create example .env file for server configuration
    - Create example training_config.json for training parameters
    - Document all configuration options
    - _Requirements: 10.5, 10.6, 10.7, 10.8, 10.9_

- [x] 13. Write integration tests
  - [x] 13.1 Write training pipeline integration test
    - Load small dataset (100 examples)
    - Run training for 1 epoch
    - Verify adapter weights are saved
    - Verify memory usage stays within bounds
    - Verify loss decreases

  - [x] 13.2 Write inference pipeline integration test
    - Start FastAPI server
    - Send completion request
    - Verify response contains valid completion
    - Verify latency is acceptable
    - Verify context is retrieved and used

  - [x] 13.3 Write extension integration test
    - Simulate typing in VS Code
    - Trigger completion provider
    - Verify request is sent to server
    - Verify completion is displayed inline
    - Verify user can accept/reject completion

  - [x] 13.4 Write context retrieval integration test
    - Build index from test repository
    - Query with various code snippets
    - Verify relevant snippets are retrieved
    - Verify retrieved context improves completion quality

  - [x] 13.5 Write error handling integration test
    - Simulate OOM, timeout, invalid request errors
    - Verify errors are handled gracefully
    - Verify system recovers or provides clear error messages

- [x] 14. Final checkpoint - Verify complete system
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation throughout implementation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- Integration tests validate end-to-end workflows across multiple components
- The implementation uses Python for backend modules and TypeScript for VS Code extension
- Memory constraints (8GB RAM) are validated throughout with property tests
- All modules operate locally for code privacy (no external API calls)
