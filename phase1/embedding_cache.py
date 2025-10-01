#!/usr/bin/env python3
"""
Advanced embedding cache system for Constitutional AI pipeline.

This module provides text-hash based caching for embeddings to avoid recomputing
duplicate text across different generations and datasets.
"""

import hashlib
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


class EmbeddingCache:
    """
    Text-hash based embedding cache with SQLite index for fast lookups.

    Features:
    - Hash-based deduplication across all datasets
    - SQLite index for fast lookups
    - Batch operations for efficiency
    - Cache statistics and cleanup utilities
    - Configurable cache size limits
    """

    def __init__(
        self,
        cache_dir: str = "data/embeddings/hash_cache",
        max_cache_size_gb: float = 10.0,
    ):
        """
        Initialize embedding cache.

        Args:
            cache_dir: Directory to store cache files
            max_cache_size_gb: Maximum cache size in GB before cleanup
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.max_cache_size_bytes = int(max_cache_size_gb * 1024 * 1024 * 1024)

        # SQLite database for fast hash lookups
        self.db_path = self.cache_dir / "embedding_index.db"
        self.init_database()

        # Statistics
        self.stats = {"cache_hits": 0, "cache_misses": 0, "cache_saves": 0}

    def init_database(self):
        """Initialize SQLite database for embedding index."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                text_hash TEXT PRIMARY KEY,
                embedding_file TEXT NOT NULL,
                text_length INTEGER NOT NULL,
                created_timestamp REAL NOT NULL,
                access_count INTEGER DEFAULT 1,
                last_accessed REAL NOT NULL
            )
        """)

        # Index for performance
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_last_accessed ON embeddings(last_accessed)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_access_count ON embeddings(access_count)"
        )

        conn.commit()
        conn.close()

    def compute_text_hash(self, text: str) -> str:
        """Compute SHA-256 hash of text content."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_cache_file_path(self, text_hash: str) -> Path:
        """Get cache file path for a text hash."""
        # Use first 2 chars for subdirectory to avoid too many files in one dir
        subdir = text_hash[:2]
        cache_subdir = self.cache_dir / subdir
        cache_subdir.mkdir(exist_ok=True)
        return cache_subdir / f"{text_hash}.npy"

    def get_embeddings(
        self, texts: List[str]
    ) -> Tuple[Dict[str, np.ndarray], List[str]]:
        """
        Get embeddings for texts, returning cached embeddings and list of texts that need computation.

        Args:
            texts: List of text strings

        Returns:
            Tuple of (cached_embeddings_dict, texts_to_compute)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cached_embeddings = {}
        texts_to_compute = []
        text_hashes = {}

        current_time = time.time()

        for text in texts:
            text_hash = self.compute_text_hash(text)
            text_hashes[text] = text_hash

            # Check if hash exists in database
            cursor.execute(
                "SELECT embedding_file FROM embeddings WHERE text_hash = ?",
                (text_hash,),
            )
            result = cursor.fetchone()

            if result:
                embedding_file = result[0]
                cache_file = self.cache_dir / embedding_file

                if cache_file.exists():
                    try:
                        # Load cached embedding
                        embedding = np.load(cache_file)
                        cached_embeddings[text] = embedding
                        self.stats["cache_hits"] += 1

                        # Update access statistics
                        cursor.execute(
                            """
                            UPDATE embeddings 
                            SET access_count = access_count + 1, last_accessed = ?
                            WHERE text_hash = ?
                        """,
                            (current_time, text_hash),
                        )

                    except Exception as e:
                        print(
                            f"⚠️  Warning: Could not load cached embedding for hash {text_hash}: {e}"
                        )
                        texts_to_compute.append(text)
                        self.stats["cache_misses"] += 1
                else:
                    # File missing, remove from database and recompute
                    cursor.execute(
                        "DELETE FROM embeddings WHERE text_hash = ?", (text_hash,)
                    )
                    texts_to_compute.append(text)
                    self.stats["cache_misses"] += 1
            else:
                texts_to_compute.append(text)
                self.stats["cache_misses"] += 1

        conn.commit()
        conn.close()

        return cached_embeddings, texts_to_compute

    def save_embeddings(self, text_embedding_pairs: List[Tuple[str, np.ndarray]]):
        """
        Save embeddings to cache.

        Args:
            text_embedding_pairs: List of (text, embedding) tuples
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        current_time = time.time()

        for text, embedding in text_embedding_pairs:
            text_hash = self.compute_text_hash(text)
            cache_file = self.get_cache_file_path(text_hash)

            try:
                # Save embedding to disk
                np.save(cache_file, embedding)

                # Get relative path for database
                relative_path = cache_file.relative_to(self.cache_dir)

                # Insert or update database record
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO embeddings 
                    (text_hash, embedding_file, text_length, created_timestamp, last_accessed, access_count)
                    VALUES (?, ?, ?, ?, ?, 1)
                """,
                    (
                        text_hash,
                        str(relative_path),
                        len(text),
                        current_time,
                        current_time,
                    ),
                )

                self.stats["cache_saves"] += 1

            except Exception as e:
                print(f"⚠️  Warning: Could not save embedding for hash {text_hash}: {e}")

        conn.commit()
        conn.close()

    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM embeddings")
        total_cached = cursor.fetchone()[0]

        cursor.execute("SELECT SUM(text_length) FROM embeddings")
        total_text_length = cursor.fetchone()[0] or 0

        conn.close()

        # Calculate disk usage
        total_size_bytes = 0
        if self.cache_dir.exists():
            for cache_file in self.cache_dir.rglob("*.npy"):
                total_size_bytes += cache_file.stat().st_size

        cache_size_mb = total_size_bytes / (1024 * 1024)
        hit_rate = (
            self.stats["cache_hits"]
            / max(1, self.stats["cache_hits"] + self.stats["cache_misses"])
        ) * 100

        return {
            "total_cached_embeddings": total_cached,
            "total_text_length": total_text_length,
            "cache_size_mb": cache_size_mb,
            "cache_hits": self.stats["cache_hits"],
            "cache_misses": self.stats["cache_misses"],
            "cache_saves": self.stats["cache_saves"],
            "hit_rate_percent": hit_rate,
        }

    def cleanup_old_cache(self, keep_percent: float = 0.8):
        """
        Clean up old cache entries to free space.

        Args:
            keep_percent: Percentage of entries to keep (removes least recently used)
        """
        if keep_percent >= 1.0:
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get total count
        cursor.execute("SELECT COUNT(*) FROM embeddings")
        total_count = cursor.fetchone()[0]

        if total_count == 0:
            conn.close()
            return

        keep_count = int(total_count * keep_percent)
        remove_count = total_count - keep_count

        if remove_count <= 0:
            conn.close()
            return

        print(
            f"🧹 Cleaning up {remove_count} old cache entries (keeping {keep_count}/{total_count})"
        )

        # Get least recently used entries
        cursor.execute(
            """
            SELECT text_hash, embedding_file FROM embeddings 
            ORDER BY last_accessed ASC 
            LIMIT ?
        """,
            (remove_count,),
        )

        entries_to_remove = cursor.fetchall()

        for text_hash, embedding_file in entries_to_remove:
            # Remove file
            cache_file = self.cache_dir / embedding_file
            try:
                if cache_file.exists():
                    cache_file.unlink()
            except Exception as e:
                print(f"⚠️  Warning: Could not remove cache file {cache_file}: {e}")

            # Remove from database
            cursor.execute("DELETE FROM embeddings WHERE text_hash = ?", (text_hash,))

        conn.commit()
        conn.close()

        print("✅ Cache cleanup complete")

    def check_and_cleanup_if_needed(self):
        """Check cache size and cleanup if needed."""
        stats = self.get_cache_stats()
        cache_size_bytes = stats["cache_size_mb"] * 1024 * 1024

        if cache_size_bytes > self.max_cache_size_bytes:
            print(
                f"🚨 Cache size ({stats['cache_size_mb']:.1f} MB) exceeds limit "
                f"({self.max_cache_size_bytes / (1024 * 1024 * 1024):.1f} GB)"
            )
            self.cleanup_old_cache(keep_percent=0.7)  # Remove 30% of old entries


def print_cache_stats(cache: EmbeddingCache):
    """Print detailed cache statistics."""
    stats = cache.get_cache_stats()

    print("\n📊 Embedding Cache Statistics:")
    print(f"  💾 Total cached embeddings: {stats['total_cached_embeddings']:,}")
    print(f"  📏 Total text length cached: {stats['total_text_length']:,} chars")
    print(f"  💿 Cache disk usage: {stats['cache_size_mb']:.1f} MB")
    print(f"  ✅ Cache hits: {stats['cache_hits']:,}")
    print(f"  ❌ Cache misses: {stats['cache_misses']:,}")
    print(f"  💾 Cache saves: {stats['cache_saves']:,}")
    print(f"  🎯 Hit rate: {stats['hit_rate_percent']:.1f}%")
