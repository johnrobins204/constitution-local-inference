#!/usr/bin/env python3
"""
Memory usage estimation for active learning pipeline.

This script estimates memory requirements for processing large datasets.
"""

import os
import sys


def estimate_memory_usage(file_path):
    """Estimate memory requirements for processing a JSON file."""

    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    # Get file size
    file_size_bytes = os.path.getsize(file_path)
    file_size_mb = file_size_bytes / (1024 * 1024)

    print(f"📁 File: {file_path}")
    print(f"💾 File size: {file_size_mb:.1f} MB")

    # Estimate record count by sampling
    print("\n🔍 Analyzing file structure...")

    with open(file_path, "r") as f:
        # Read first few lines to estimate average record size
        sample_lines = []
        for i, line in enumerate(f):
            if i >= 100:  # Sample first 100 records
                break
            sample_lines.append(line)

    if not sample_lines:
        print("❌ No data found in file")
        return

    # Calculate average line size
    total_chars = sum(len(line) for line in sample_lines)
    avg_line_size = total_chars / len(sample_lines)
    estimated_records = file_size_bytes / avg_line_size

    print(f"📊 Estimated records: {estimated_records:,.0f}")
    print(f"📏 Average record size: {avg_line_size:.1f} bytes")

    # Memory estimates
    print("\n💭 Memory estimates:")

    # JSON parsing overhead
    json_memory_mb = file_size_mb * 2.5  # Typically 2-3x file size
    print(f"  📋 JSON parsing: ~{json_memory_mb:.1f} MB")

    # DataFrame memory
    df_memory_mb = json_memory_mb * 1.5  # Additional overhead for DataFrame
    print(f"  🐼 Pandas DataFrame: ~{df_memory_mb:.1f} MB")

    # Embeddings memory (768 dimensions, float32)
    embedding_memory_mb = (estimated_records * 768 * 4) / (1024 * 1024)
    print(f"  🧠 Embeddings (768-dim): ~{embedding_memory_mb:.1f} MB")

    # Model predictions memory
    model_memory_mb = embedding_memory_mb * 0.1  # Much smaller
    print(f"  🎯 Model predictions: ~{model_memory_mb:.1f} MB")

    # Total peak memory
    peak_memory_mb = max(df_memory_mb, embedding_memory_mb) + 500  # Base overhead
    print(
        f"  🔥 Peak memory usage: ~{peak_memory_mb:.1f} MB ({peak_memory_mb / 1024:.1f} GB)"
    )

    # Recommendations
    print("\n💡 Recommendations:")
    if peak_memory_mb > 4000:  # > 4GB
        print("  ⚠️  HIGH MEMORY USAGE - Batch processing STRONGLY recommended")
        print("  📦 Use batch_size=1000 for embeddings")
        print("  🎯 Use batch_size=5000 for model predictions")
    elif peak_memory_mb > 2000:  # > 2GB
        print("  ⚡ Moderate memory usage - Batch processing recommended")
        print("  📦 Consider batch_size=2000 for embeddings")
    else:
        print("  ✅ Low memory usage - Can process entire dataset at once")

    return {
        "file_size_mb": file_size_mb,
        "estimated_records": int(estimated_records),
        "peak_memory_mb": peak_memory_mb,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python memory_estimate.py <json_file>")
        sys.exit(1)

    file_path = sys.argv[1]
    estimate_memory_usage(file_path)
