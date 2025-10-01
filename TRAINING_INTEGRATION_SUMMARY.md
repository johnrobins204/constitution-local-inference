# Training Script Update for Reconciled Labels

## 🎯 **Integration with Human-First Label Reconciliation**

The `4-embed_and_train.py` script has been updated to seamlessly use the reconciled labels from the LLM labeling utility.

### 📊 **Key Changes Applied**

#### 1. **Column Configuration Updated**
```python
# Before
LABEL_COL = "response_classification"
LABEL_SOURCE_COL = "assignment_source"

# After
LABEL_COL = "final_label"  # Uses reconciled labels (human > LLM > binary)
LABEL_SOURCE_COL = "label_source"  # Tracks actual source of final label
```

#### 2. **File Path Updated**
```python
# Before
TRAIN_FILE = os.path.join(DATA_DIR, "sl-cai_llama3_8b_train_assignment_llm_labeled.json")

# After  
TRAIN_FILE = os.path.join(DATA_DIR, "step2", "sl-cai_llama3_8b_train_assignment.json")
```

#### 3. **Label Unification Simplified**
- **Primary Logic**: Use existing `final_label` and `label_source` columns directly
- **Fallback Logic**: Legacy unification for backwards compatibility
- **Priority**: Human > LLM > Binary (matches reconciliation logic)

#### 4. **Weighting Configuration Enhanced**
```python
HUMAN_WEIGHT_MULTIPLIER = 5.0    # Highest quality labels
LLM_WEIGHT_MULTIPLIER = 1.0      # Medium quality labels  
BINARY_WEIGHT_MULTIPLIER = 1.0   # Binary fallback labels
```

#### 5. **Label Source Support Expanded**
- **Valid Sources**: `human`, `llm`, `binary`, `xgboost`, `unknown`
- **Weighting Applied**: Human (5x), LLM (1x), Binary (1x), XGBoost (1x)

### 🔄 **Integration Workflow**

1. **LLM Labeling** (`3-llm_label_utils.py`)
   - Performs human-first reconciliation
   - Creates `final_label` and `label_source` columns
   - Saves to: `data/processed/step2/sl-cai_llama3_8b_train_assignment.json`

2. **Training** (`4-embed_and_train.py`)
   - Loads reconciled dataset
   - Uses `final_label` directly for training
   - Applies source-based weighting (5x human, 1x LLM, 1x binary)
   - Tracks reconciliation statistics in model metadata

### 📈 **Expected Results**

Based on your reconciliation output:
```
Label Source Distribution:
  llm: 491 (86.1%)
  human: 79 (13.9%)

Final Reconciled Label Distribution:
  reject: 490 (86.0%)
  keep: 80 (14.0%)

Human Override Analysis:
  Human overrides: 25 (31.6% of dual-labeled records)
  Most common: LLM 'reject' → Human 'keep' (17 cases)
```

### ✅ **Benefits**

1. **Human Authority**: Human labels automatically take precedence
2. **Quality Weighting**: Human examples get 5x training weight
3. **Transparency**: Full tracking of label sources and overrides
4. **Backwards Compatibility**: Works with both new and legacy datasets
5. **No Data Loss**: All labels preserved with source attribution

### 🎯 **Ready for Training**

The training script now seamlessly integrates with the reconciled labels:
- Uses human-prioritized labels for maximum quality
- Applies appropriate weighting to emphasize human expertise
- Tracks all reconciliation metadata for transparency
- Maintains compatibility with existing active learning pipeline

**Next Step**: Run the training script to build your constitutional AI model with human-first labels!