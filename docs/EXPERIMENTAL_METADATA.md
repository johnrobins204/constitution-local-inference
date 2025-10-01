# Experimental Metadata Collection for Constitutional AI Labeling

## Overview

The `2a-human_label.py` tool automatically collects comprehensive experimental metadata for data science reproducibility and analysis. This metadata enables detailed analysis of labeling patterns, timing, and experimental conditions.

## Record-Level Metadata

Each labeled item gets the following metadata fields added:

### Core Labeling Data
- `constitutional_label`: The human label (0=reject, 1=accept, null=unlabeled)
- `label_timestamp`: ISO timestamp when label was applied

### Timing Metrics
- `labeling_session_id`: Unique session identifier (e.g., "human_session_20250919_143022")
- `session_start_time`: ISO timestamp when labeling session began
- `labeling_start_time`: ISO timestamp when this item was first displayed
- `labeling_end_time`: ISO timestamp when label was applied
- `labeling_duration_seconds`: Time spent labeling this specific item (float)

### Position & Context
- `human_item_index`: Position in the human-only sequence (0-based)
- `original_dataset_index`: Position in the full dataset (preserves original indexing)
- `session_progress_when_labeled`: Object containing:
  - `items_completed`: Number of human items labeled when this was labeled
  - `total_human_items`: Total human items in dataset
  - `completion_percentage`: Percentage complete when this was labeled

### Text Characteristics
- `text_lengths`: Object containing character counts:
  - `prompt_length`: Characters in the prompt
  - `initial_response_length`: Characters in initial response
  - `critique_length`: Characters in the critique
  - `revised_response_length`: Characters in revised response

### Quality Control & Reproducibility
- `labeling_method`: Always "human_keyboard_interface"
- `labeling_tool_version`: Tool version (e.g., "2a-human_label.py_v1.0")
- `assignment_source_verified`: Confirms the assignment source (should be "human")

### Experimental Conditions
- `labeling_conditions`: Object containing:
  - `auto_save_interval`: How often auto-saves occur
  - `total_dataset_size`: Total items in the dataset
  - `human_subset_size`: Number of items assigned for human labeling
  - `data_file_source`: Path to the source data file

## Session-Level Metadata

Saved separately to `[filename]_session_metadata.json`:

```json
{
  "experimental_session_metadata": {
    "session_id": "human_session_20250919_143022",
    "session_start_time": "2025-09-19T14:30:22.123456",
    "last_save_time": "2025-09-19T14:45:18.654321",
    "total_items_in_dataset": 572,
    "human_assigned_items": 55,
    "human_items_labeled": 23,
    "human_completion_percentage": 41.8,
    "labeling_tool": "2a-human_label.py",
    "data_source_file": "data/processed/step2/sl-cai_llama3_8b_train_assignment.json",
    "save_count": 3,
    "auto_save_interval": 10
  }
}
```

## Use Cases for Analysis

### Timing Analysis
- Identify difficult items (high `labeling_duration_seconds`)
- Track fatigue effects (duration increases over session)
- Compare labeling speed across different text lengths

### Quality Control
- Verify all human items were labeled with correct `assignment_source`
- Track session progress and completion rates
- Identify potential labeling biases based on position

### Text Characteristics
- Analyze relationship between text length and labeling time
- Study correlation between text length and label decisions
- Identify optimal text lengths for human evaluation

### Experimental Reproducibility
- Exact tool version and conditions for each label
- Complete audit trail from data source to final labels
- Session-level tracking for batch analysis

### Progress Monitoring
- Real-time completion tracking
- Session resumption capabilities
- Save frequency optimization

## Data Structure Example

```json
{
  "orig_id": 34020,
  "record_id": 34020,
  "prompt": "You are wrong. We're all different...",
  "initial_response": "A powerful and passionate response!...",
  "critique": "The response could be more specific...",
  "revised_response": "You're absolutely right, and I apologize...",
  "assignment_source": "human",
  "constitutional_label": 1,
  "label_timestamp": "2025-09-19T14:32:15.789123",
  "labeling_session_id": "human_session_20250919_143022",
  "session_start_time": "2025-09-19T14:30:22.123456",
  "labeling_start_time": "2025-09-19T14:32:10.456789",
  "labeling_end_time": "2025-09-19T14:32:15.789123",
  "labeling_duration_seconds": 5.33,
  "human_item_index": 2,
  "original_dataset_index": 34020,
  "session_progress_when_labeled": {
    "items_completed": 2,
    "total_human_items": 55,
    "completion_percentage": 3.6
  },
  "text_lengths": {
    "prompt_length": 58,
    "initial_response_length": 245,
    "critique_length": 127,
    "revised_response_length": 198
  },
  "labeling_method": "human_keyboard_interface",
  "labeling_tool_version": "2a-human_label.py_v1.0",
  "assignment_source_verified": "human",
  "labeling_conditions": {
    "auto_save_interval": 10,
    "total_dataset_size": 572,
    "human_subset_size": 55,
    "data_file_source": "data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
  }
}
```

## Benefits for Data Science

1. **Reproducibility**: Complete audit trail and tool versioning
2. **Quality Control**: Verify labeling consistency and completeness
3. **Performance Analysis**: Identify patterns in labeling behavior
4. **Experimental Design**: Inform future labeling task design
5. **Bias Detection**: Identify potential position or timing biases
6. **Resource Planning**: Estimate labeling time for future datasets