# Parameterization and Configuration Guide

## Overview

The `2a-human_label.py` tool is now highly parameterizable, allowing you to customize it for different labeling tasks, data formats, and experimental conditions without modifying the code.

## Key Parameterization Opportunities

### 1. **Assignment Source Filtering**
- **Default**: `"human"` (only human-assigned items)
- **Options**: `"human"`, `"llm"`, or `null` (all items)
- **Use Case**: Label different subsets of your data

### 2. **Text Field Mappings**
- **Configurable**: Map display fields to your data structure
- **Default**: Standard constitutional AI fields (prompt, initial_response, critique, revised_response)
- **Use Case**: Adapt to different data schemas

### 3. **Display Parameters**
- **Configurable**: Maximum characters shown for each text field
- **Use Case**: Optimize display for different screen sizes or text lengths

### 4. **Label Field Names**
- **Configurable**: Field names for labels and timestamps
- **Use Case**: Integrate with existing labeling schemas

### 5. **Session Management**
- **Configurable**: Session prefixes, auto-save intervals, logging directories
- **Use Case**: Organize experiments and manage different labeling campaigns

## Configuration Methods

### 1. Command Line Arguments (Quick Changes)
```bash
# Filter for LLM items only
python 2a-human_label.py data.json --filter llm

# Change auto-save interval
python 2a-human_label.py data.json --save-interval 5

# Use all items (no filtering)
python 2a-human_label.py data.json --filter none
```

### 2. Configuration Files (Full Customization)
```bash
# Generate example config
python 2a-human_label.py --generate-config my_config.json

# Use custom config
python 2a-human_label.py data.json --config my_config.json
```

### 3. Default Configuration (Built-in)
The tool works out-of-the-box with sensible defaults for constitutional AI labeling.

## Configuration File Structure

```json
{
  "default_data_file": "path/to/default/data.json",
  "log_dir": "logs/directory",
  "assignment_source_filter": "human",
  "auto_save_interval": 10,
  "prompt_max_chars": 500,
  "initial_response_max_chars": 800,
  "critique_max_chars": 600,
  "revised_response_max_chars": 800,
  "label_field": "constitutional_label",
  "timestamp_field": "label_timestamp",
  "session_prefix": "human_session",
  "tool_version": "2a-human_label.py_v2.0",
  "labeling_method": "human_keyboard_interface",
  "text_fields": {
    "prompt": "prompt",
    "initial_response": "initial_response",
    "critique": "critique",
    "revised_response": "revised_response"
  }
}
```

## Use Cases and Examples

### 1. **Different Data Schemas**
For data with different field names:
```json
{
  "text_fields": {
    "prompt": "user_query",
    "initial_response": "model_output",
    "critique": "feedback",
    "revised_response": "improved_output"
  }
}
```

### 2. **Binary Classification Tasks**
For simple accept/reject labeling:
```json
{
  "text_fields": {
    "prompt": "input_text",
    "initial_response": "response_text"
  },
  "prompt_max_chars": 1000,
  "initial_response_max_chars": 1500
}
```

### 3. **Different Experimental Conditions**
For faster labeling sessions:
```json
{
  "auto_save_interval": 5,
  "prompt_max_chars": 300,
  "initial_response_max_chars": 500,
  "session_prefix": "fast_session"
}
```

### 4. **LLM vs Human Labeling**
Separate configurations for different labelers:

**Human Config (`human_config.json`)**:
```json
{
  "assignment_source_filter": "human",
  "auto_save_interval": 10,
  "session_prefix": "human_session"
}
```

**LLM Config (`llm_config.json`)**:
```json
{
  "assignment_source_filter": "llm", 
  "auto_save_interval": 25,
  "session_prefix": "llm_session"
}
```

### 5. **Quality Control Labeling**
For reviewing all items regardless of assignment:
```json
{
  "assignment_source_filter": null,
  "session_prefix": "qa_review",
  "auto_save_interval": 5
}
```

## Advanced Parameterization

### Custom Text Processing
The tool can be extended for different text processing needs:
- **Truncation lengths**: Control how much text is displayed
- **Field selection**: Choose which fields to show
- **Display formatting**: Icons and labels are configurable

### Experimental Metadata
All metadata collection is parameterized:
- **Session identification**: Custom prefixes and IDs
- **Tool versioning**: Track different configurations
- **Timing metrics**: Consistent across all configurations

### Integration Compatibility
Parameters support integration with:
- **Different data formats**: JSON, JSONL, custom schemas
- **Existing workflows**: Compatible field names and structures
- **Analysis pipelines**: Consistent metadata structure

## Recommended Configurations

### 1. **Standard Constitutional AI**
```bash
python 2a-human_label.py --config configs/labeling_config_example.json
```

### 2. **LLM Item Review**
```bash
python 2a-human_label.py --config configs/llm_labeling_config.json
```

### 3. **Quick Annotation**
```bash
python 2a-human_label.py data.json --save-interval 5 --filter none
```

### 4. **Mobile/Small Screen**
Create config with shorter text limits:
```json
{
  "prompt_max_chars": 200,
  "initial_response_max_chars": 300,
  "critique_max_chars": 250,
  "revised_response_max_chars": 300
}
```

## Benefits of Parameterization

1. **Reusability**: Same tool for different labeling tasks
2. **Flexibility**: Adapt to different data formats and requirements
3. **Consistency**: Standardized metadata collection across experiments
4. **Maintainability**: No code changes needed for new experiments
5. **Reproducibility**: Configuration files ensure consistent setups
6. **Collaboration**: Share configs instead of modified code
7. **Experimentation**: Easy A/B testing of different configurations

## Command Line Reference

```bash
# Basic usage
python 2a-human_label.py [data_file]

# With configuration file
python 2a-human_label.py [data_file] --config config.json

# Override specific settings
python 2a-human_label.py [data_file] --filter llm --save-interval 5

# Generate example configuration
python 2a-human_label.py --generate-config my_config.json

# Help
python 2a-human_label.py --help
```

This parameterization makes the tool suitable for a wide range of labeling tasks while maintaining the simple, intuitive interface for actual labeling work.