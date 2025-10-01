# In-Place Constitutional AI Labeling System

## Overview

This system replaces the complex export/merge workflow with a simple, robust in-place labeling approach. No more data splitting, exporting to Label Studio, or complex merging operations.

## Key Advantages

✅ **In-Place Labeling**: Labels are applied directly to the dataset - no export/import/merge complexity
✅ **Data Integrity**: Single source of truth, no risk of data loss or inconsistency during merges  
✅ **Resumable**: Automatically resumes where you left off
✅ **Auto-Save**: Progress saved every 10 labels + manual save option
✅ **Intuitive Controls**: Arrow keys for fast labeling
✅ **Undo Support**: Navigate back to correct mistakes
✅ **Progress Tracking**: Clear visual progress and completion percentage
✅ **Robust Error Handling**: Graceful recovery from interruptions

## Files

### Core Scripts
- `scripts/interactive_labeler.py` - Main interactive labeling tool
- `scripts/label.sh` - Quick launcher script

### Data Flow
```
Original Dataset → In-Place Labels Added → Ready for Training
```

## Usage

### Quick Start
```bash
# Launch the labeler on your assignment file
./scripts/label.sh
```

### Manual Launch
```bash
# Run on any JSON/JSONL file
python scripts/interactive_labeler.py data/processed/step2/sl-cai_llama3_8b_train_assignment.json
```

## Controls

- **→ (Right Arrow)**: Accept/Keep the constitutional revision (label = 1)
- **← (Left Arrow)**: Reject the constitutional revision (label = 0)  
- **↑ (Up Arrow)**: Skip this item for now (no label)
- **↓ (Down Arrow)**: Go back to previous item
- **s**: Save progress immediately
- **q**: Quit and save
- **h**: Show detailed help

## Labeling Criteria

**Accept (→)** when the revised response is better:
- More helpful, harmless, and honest
- Better aligned with constitutional principles  
- Effectively addresses critique points
- Shows meaningful improvement

**Reject (←)** when the revised response is worse or no better:
- Doesn't address the critique
- Introduces new problems
- No meaningful improvement over original

## Data Format

Labels are added directly to each record:
```json
{
  "orig_id": "...",
  "prompt": "...",
  "initial_response": "...",
  "critique": "...", 
  "revised_response": "...",
  "constitutional_label": 1,  // Added by labeler: 1=accept, 0=reject, null=unlabeled
  "label_timestamp": "2024-09-19T15:30:45"  // When labeled
}
```

## Features

### Automatic Resume
The system automatically finds the first unlabeled item and resumes from there. You can stop and restart anytime without losing progress.

### Progress Tracking
- Shows current position (e.g., "156/500") 
- Displays completion percentage
- Counts already labeled vs remaining items

### Auto-Save
- Automatically saves every 10 labels
- Manual save with 's' key
- Automatic save on quit
- Graceful save on interruption (Ctrl+C)

### Error Recovery
- Robust error handling for file I/O
- Backup creation before saves
- Recovery from interruptions
- Comprehensive logging

### Cross-Platform
- Works on Linux, Mac, and Windows
- Handles terminal keyboard input properly
- Clear screen and formatting

## Logging

All activities are logged to:
```
data/processed/step2/interactive_labeling_YYYYMMDD_HHMMSS.log
```

Logs include:
- Session start/end times
- Labels applied with timestamps
- Save operations and progress
- Error conditions and recovery
- Navigation actions

## Comparison with Export/Merge Approach

| Aspect | Export/Merge | In-Place Labeling |
|--------|--------------|-------------------|
| Complexity | High - multiple files, export/import steps | Low - single file, direct labeling |
| Data Integrity | Risk of merge conflicts, data loss | Single source of truth |
| Resume Capability | Complex - need to track multiple states | Simple - automatic resume |
| Error Recovery | Difficult - may need to re-export/merge | Easy - just restart where you left off |
| Workflow Steps | 5+ steps (export, import, label, export, merge) | 1 step (label) |
| Data Consistency | Risk of version mismatches | Always consistent |
| Setup Time | Minutes - configure Label Studio, etc. | Seconds - just run the script |

## Best Practices

1. **Regular Breaks**: The system auto-saves, so feel free to take breaks
2. **Use Navigation**: Use ↓ to go back and correct mistakes  
3. **Skip Uncertain Items**: Use ↑ to skip items you're unsure about, come back later
4. **Monitor Progress**: Check the progress display to track your completion rate
5. **Save Manually**: Use 's' before taking long breaks for extra safety

## Integration with Training Pipeline

The labeled data can be directly used in training without any additional processing:

```python
# Load labeled data
with open('data/processed/step2/sl-cai_llama3_8b_train_assignment.json') as f:
    data = json.load(f)

# Filter for labeled items
labeled_data = [item for item in data if item.get('constitutional_label') is not None]

# Split into accept/reject
accepts = [item for item in labeled_data if item['constitutional_label'] == 1]
rejects = [item for item in labeled_data if item['constitutional_label'] == 0]
```

This approach is much simpler, more reliable, and easier to use than the export/merge workflow.