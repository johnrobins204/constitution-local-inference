#!/bin/bash
"""
Quick launcher for the human constitutional AI labeler.
This script automatically finds and launches the labeler on your assignment file.
Only processes items marked for human labeling.
"""

# Configuration
ASSIGNMENT_FILE="data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
LABELER_SCRIPT="phase1/2a-human_label.py"

echo "🚀 Constitutional AI Human Labeler Launcher"
echo "============================================"

# Check if assignment file exists
if [ ! -f "$ASSIGNMENT_FILE" ]; then
    echo "❌ Assignment file not found: $ASSIGNMENT_FILE"
    echo "Please run the sampling script first to generate the assignment file."
    exit 1
fi

# Check if labeler script exists
if [ ! -f "$LABELER_SCRIPT" ]; then
    echo "❌ Labeler script not found: $LABELER_SCRIPT"
    exit 1
fi

# Count total and labeled items (human only)
echo "📊 Checking current progress..."
TOTAL_ALL=$(jq length "$ASSIGNMENT_FILE")
TOTAL_HUMAN=$(jq '[.[] | select(.assignment_source == "human")] | length' "$ASSIGNMENT_FILE")
LABELED_HUMAN=$(jq '[.[] | select(.assignment_source == "human" and .constitutional_label != null)] | length' "$ASSIGNMENT_FILE")

echo "   Total items in file: $TOTAL_ALL"
echo "   Human-assigned items: $TOTAL_HUMAN"
echo "   Already labeled (human): $LABELED_HUMAN"
echo "   Remaining (human): $((TOTAL_HUMAN - LABELED_HUMAN))"
echo

# Launch the labeler
echo "🎮 Launching human labeler..."
echo "   File: $ASSIGNMENT_FILE"
echo "   Use arrow keys to label: → (accept) ← (reject) ↑ (skip) ↓ (back)"
echo "   Press 'h' for help, 's' to save, 'q' to quit"
echo

python "$LABELER_SCRIPT" "$ASSIGNMENT_FILE"