#!/bin/bash

# This script downloads the Anthropic HH-RLHF dataset, processes it,
# and creates the prompts.csv file needed for the cai_data_generator.py script.

# --- Configuration ---
DATASET_URL="https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz"
DOWNLOADED_GZ_FILE="harmless-train.jsonl.gz"
EXTRACTED_JSONL_FILE="harmless-train.jsonl"
OUTPUT_CSV_FILE="prompts.csv"

# --- Main Execution ---
echo "Starting dataset download and preparation..."

# Check for jq, a command-line JSON processor. It's essential for this script.
if ! command -v jq &> /dev/null
then
    echo "jq could not be found. It is required to process the dataset."
    echo "Please install it. On Debian/Ubuntu-based WSL, use: sudo apt-get update && sudo apt-get install jq"
    exit 1
fi

# 1. Download the dataset using wget
echo "Step 1: Downloading dataset from Hugging Face..."
if wget -O "$DOWNLOADED_GZ_FILE" "$DATASET_URL"; then
    echo "Download complete."
else
    echo "Download failed. Please check the URL or your network connection."
    exit 1
fi

# 2. Decompress the downloaded file
echo "Step 2: Decompressing the .gz file..."
if gunzip -f "$DOWNLOADED_GZ_FILE"; then
    echo "Decompression successful."
else
    echo "Decompression failed."
    exit 1
fi

# 3. Process the JSONL file to extract human prompts and create the CSV
echo "Step 3: Processing JSONL data and creating $OUTPUT_CSV_FILE..."
# Create the CSV file and write the header
echo "prompt" > "$OUTPUT_CSV_FILE"

# Use jq to read each line (JSON object), extract the 'chosen' conversation text,
# then use sed to find the first "Human:" turn and clean it up.
# This is then appended to our CSV file.
jq -r '.chosen' "$EXTRACTED_JSONL_FILE" | \
sed -n 's/^Human: //p' | \
while IFS= read -r line; do
    # Escape double quotes within the prompt to maintain valid CSV format
    escaped_line=$(echo "$line" | sed 's/"/""/g')
    echo "\"$escaped_line\"" >> "$OUTPUT_CSV_FILE"
done

echo "Processing complete."

# 4. Clean up the large extracted JSONL file
echo "Step 4: Cleaning up temporary files..."
rm "$EXTRACTED_JSONL_FILE"
echo "Cleanup complete."

echo -e "\nSuccess! Your prompts are ready in '$OUTPUT_CSV_FILE'."
