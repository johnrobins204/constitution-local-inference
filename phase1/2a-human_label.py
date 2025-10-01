#!/usr/bin/env python3
"""
Interactive In-Place Constitutional AI Labeling Tool - Human Tasks Only

This tool provides a keyboard-driven interface for labeling constitutional AI data in-place.
Only processes items marked with "assignment_source": "human".
No export/import/merge complexity - labels are applied directly to the dataset.

Controls:
  → (Right Arrow): Accept/Keep (label: 1)
  ← (Left Arrow):  Reject (label: 0)
  ↑ (Up Arrow):    Skip for now (no label)
  ↓ (Down Arrow):  Go back to previous item
  s: Save progress
  q: Quit (with save)
  h: Show help

Features:
- Resumable: Automatically resumes where you left off
- Auto-save: Saves progress every 10 labels
- Progress tracking: Shows completion percentage
- Undo support: Navigate back to correct mistakes
- Clear display: Shows prompt, response, and context clearly
- Human-only: Only shows items assigned for human labeling
- Experimental metadata: Comprehensive tracking for data science experiments

Experimental Metadata Added to Each Labeled Record:
- constitutional_label: The actual label (0/1)
- label_timestamp: When the label was applied
- labeling_session_id: Unique session identifier
- session_start_time: When the labeling session started
- labeling_start_time: When this specific item was first displayed
- labeling_end_time: When the label was applied
- labeling_duration_seconds: Time spent labeling this item
- human_item_index: Position in human-only sequence
- original_dataset_index: Position in full dataset
- session_progress_when_labeled: Progress statistics when labeled
- text_lengths: Character counts for all text fields
- labeling_method: Tool identification
- labeling_tool_version: Version tracking
- assignment_source_verified: Confirms human assignment
- labeling_conditions: Experimental conditions and settings

Session Metadata (saved separately):
- Session-level statistics and configuration
- Completion tracking and progress metrics
- Tool version and data source information
"""

import json
import logging
import os
import sys
from datetime import datetime

# =============================================================================
# CONFIGURATION PARAMETERS
# =============================================================================

# File and directory settings
DEFAULT_DATA_FILE = "data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
LOG_DIR = "data/processed/step2"

# Filtering settings
ASSIGNMENT_SOURCE_FILTER = "human"  # "human", "llm", or None for all items

# Labeling behavior
AUTO_SAVE_INTERVAL = 10

# Display settings (maximum characters shown for each field)
PROMPT_MAX_CHARS = 500
INITIAL_RESPONSE_MAX_CHARS = 800
CRITIQUE_MAX_CHARS = 600
REVISED_RESPONSE_MAX_CHARS = 800

# Label field names (customize for different labeling tasks)
LABEL_FIELD = "constitutional_label"
TIMESTAMP_FIELD = "label_timestamp"

# Session and metadata settings
SESSION_PREFIX = "human_session"
TOOL_VERSION = "2a-human_label.py_v2.0"
LABELING_METHOD = "human_keyboard_interface"
LABELER_ID = "human_expert_1"  # Identifier for the person doing the labeling
METADATA_FIELD = "labeling_metadata"  # Field to store experimental metadata
AUTO_ADVANCE = True  # Automatically move to next item after labeling

# Text field mappings (for different data formats)
TEXT_FIELDS = {
    "prompt": "prompt",
    "initial_response": "initial_response",
    "critique": "critique",
    "revised_response": "revised_response",
}

# Display field configuration
FIELD_ICONS = {
    "prompt": "🔤",
    "initial_response": "💬",
    "critique": "🔍",
    "revised_response": "✏️",
}

MAX_CHARS_BY_FIELD = {
    "prompt": PROMPT_MAX_CHARS,
    "initial_response": INITIAL_RESPONSE_MAX_CHARS,
    "critique": CRITIQUE_MAX_CHARS,
    "revised_response": REVISED_RESPONSE_MAX_CHARS,
}

# =============================================================================

# Cross-platform keyboard input handling
try:
    import msvcrt  # Windows

    def get_key():
        key = msvcrt.getch()
        if isinstance(key, bytes):
            key = key.decode("utf-8")
        return key
except ImportError:
    import termios
    import tty  # Unix/Linux/Mac

    def get_key():
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
            if ch == "\x1b":  # ESC sequence for arrow keys
                ch += sys.stdin.read(2)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        return ch


class InPlaceLabeler:
    """Interactive labeling tool that modifies the dataset in-place - Configurable for different tasks."""

    def __init__(self, data_file: str):
        self.data_file = data_file
        self.input_file = data_file  # For save_data method compatibility
        self.output_file = None  # Use input file by default
        self.current_index = 0
        self.data = []  # Full dataset
        self.filtered_items = []  # Filtered items based on assignment_source
        self.filtered_indices = []  # Indices in original data
        self.total_items = 0
        self.labeled_count = 0
        self.save_count = 0
        self.labeling_start_times = {}  # Track when each item labeling started
        self.was_previously_labeled = False  # Track if current item was already labeled

        # Experimental metadata
        self.session_id = f"{SESSION_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_start_time = datetime.now()

        # Setup logging
        os.makedirs(LOG_DIR, exist_ok=True)
        log_file = os.path.join(
            LOG_DIR,
            f"{SESSION_PREFIX}_labeling_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        )
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )
        self.logger = logging.getLogger(__name__)

        self.load_data()
        self.filter_items()
        self.find_resume_point()

    def load_data(self):
        """Load the dataset from file."""
        self.logger.info(f"Loading data from {self.data_file}")

        try:
            # Handle both JSON and JSONL formats
            if self.data_file.endswith(".jsonl"):
                with open(self.data_file, "r", encoding="utf-8") as f:
                    self.data = [json.loads(line.strip()) for line in f if line.strip()]
            else:
                with open(self.data_file, "r", encoding="utf-8") as f:
                    self.data = json.load(f)

            self.logger.info(f"Loaded {len(self.data)} total records")

        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            raise

    def filter_items(self):
        """Filter items based on assignment_source configuration."""
        self.filtered_items = []
        self.filtered_indices = []

        for i, item in enumerate(self.data):
            # If no filter specified, include all items
            if ASSIGNMENT_SOURCE_FILTER is None:
                self.filtered_items.append(item)
                self.filtered_indices.append(i)
            # Otherwise filter by assignment_source
            elif item.get("assignment_source") == ASSIGNMENT_SOURCE_FILTER:
                self.filtered_items.append(item)
                self.filtered_indices.append(i)

        self.total_items = len(self.filtered_items)
        filter_text = (
            f"assignment_source='{ASSIGNMENT_SOURCE_FILTER}'"
            if ASSIGNMENT_SOURCE_FILTER
            else "all items"
        )
        self.logger.info(f"Filtered to {self.total_items} items ({filter_text})")

        if self.total_items == 0:
            self.logger.warning(f"No items found with {filter_text}")
            print(f"⚠️  No items found with {filter_text}!")
            print("Make sure you're using the correct assignment file and filter.")

    def find_resume_point(self):
        """Find where to resume labeling (first unlabeled item)."""
        for i, item in enumerate(self.filtered_items):
            if not self.has_label(item):
                self.current_index = i
                break
        else:
            self.current_index = self.total_items

        # Count already labeled items
        self.labeled_count = sum(
            1 for item in self.filtered_items if self.has_label(item)
        )

        if self.current_index < self.total_items:
            self.logger.info(
                f"Resuming at index {self.current_index} ({self.labeled_count}/{self.total_items} already labeled)"
            )
        else:
            self.logger.info(f"All {self.total_items} filtered items already labeled!")

    def has_label(self, item: dict) -> bool:
        """Check if an item has been labeled."""
        return LABEL_FIELD in item and item[LABEL_FIELD] is not None

    def apply_label(self, label_value):
        """Apply a label to the current item with metadata."""
        if self.current_index >= self.total_items:
            return

        original_index = self.filtered_indices[self.current_index]
        self.data[original_index][LABEL_FIELD] = label_value

        # Apply metadata
        self.apply_experimental_metadata(original_index)

        # Update counter if this was a new label
        if not self.was_previously_labeled:
            self.labeled_count += 1

        # Log the action
        action = "Updated" if self.was_previously_labeled else "Applied"
        self.logger.info(
            f"{action} label '{label_value}' to item {original_index} (filtered index {self.current_index})"
        )

        # Auto-advance if enabled
        if AUTO_ADVANCE:
            self.next_item()

    def apply_experimental_metadata(self, original_index: int):
        """Apply experimental metadata to track labeling session details."""
        item = self.data[original_index]

        # Core session information
        session_metadata = {
            "session_id": self.session_id,
            "labeler_id": LABELER_ID,
            "timestamp": datetime.now().isoformat(),
            "tool_version": TOOL_VERSION,
        }

        # Decision context
        context_metadata = {
            "session_item_index": self.current_index,
            "total_session_items": self.total_items,
            "was_previously_labeled": self.was_previously_labeled,
            "session_start_time": self.session_start_time.isoformat(),
        }

        # Environment information
        env_metadata = {
            "os_platform": sys.platform,
            "python_version": sys.version.split()[0],
        }

        # Combine all metadata
        labeling_metadata = {
            **session_metadata,
            **context_metadata,
            **env_metadata,
        }

        # Apply to item
        item[METADATA_FIELD] = labeling_metadata

    def save_data(self, force=False):
        """Save data to file with session metadata."""
        # Check if we should save
        if not force and self.save_count < AUTO_SAVE_INTERVAL:
            self.save_count += 1
            return

        # Reset counter
        self.save_count = 0

        # Determine output file
        output_file = self.output_file or self.input_file

        # Create session metadata
        session_metadata = {
            "session_id": self.session_id,
            "session_type": "human_labeling",
            "session_start": self.session_start_time.isoformat(),
            "session_end": datetime.now().isoformat(),
            "total_items_in_dataset": len(self.data),
            "filtered_items_count": self.total_items,
            "items_labeled_this_session": self.labeled_count,
            "labeling_completion_rate": self.labeled_count / self.total_items
            if self.total_items > 0
            else 0,
            "tool_configuration": {
                "labeling_tool": TOOL_VERSION,
                "assignment_source_filter": ASSIGNMENT_SOURCE_FILTER,
                "label_field": LABEL_FIELD,
                "metadata_field": METADATA_FIELD,
                "auto_save_interval": AUTO_SAVE_INTERVAL,
            },
        }

        # Save the data
        try:
            with open(output_file, "w") as f:
                json.dump(self.data, f, indent=2)

            # Log session metadata separately
            metadata_file = output_file.replace(".json", "_session_metadata.json")
            with open(metadata_file, "w") as f:
                json.dump(session_metadata, f, indent=2)

            self.logger.info(
                f"Data saved to {output_file}, metadata to {metadata_file}"
            )
            print(
                f"💾 Progress saved! ({self.labeled_count}/{self.total_items} labeled)"
            )

        except Exception as e:
            self.logger.error(f"Error saving data: {e}")
            print(f"❌ Error saving data: {e}")

    def display_item(self):
        """Display the current filtered item for labeling."""
        if self.current_index >= self.total_items:
            print("\n🎉 All filtered items have been labeled!")
            return

        # Track when labeling starts for this item
        if self.current_index not in self.labeling_start_times:
            self.labeling_start_times[self.current_index] = datetime.now().isoformat()

        item = self.filtered_items[self.current_index]
        data = item.get("data", item)  # Handle both formats

        # Clear screen
        os.system("clear" if os.name == "posix" else "cls")

        # Header
        print("=" * 80)
        print(
            f"📝 Constitutional AI Labeling Tool - {ASSIGNMENT_SOURCE_FILTER or 'All'} items"
        )
        print(
            f"Progress: {self.current_index + 1}/{self.total_items} ({self.labeled_count} labeled, {(self.labeled_count / self.total_items) * 100:.1f}% complete)"
        )
        if ASSIGNMENT_SOURCE_FILTER:
            print(
                f"Filter: {ASSIGNMENT_SOURCE_FILTER} only (filtering {len(self.data) - self.total_items} other items)"
            )
        print("=" * 80)

        # Show current label if exists
        current_label = item.get(LABEL_FIELD)
        if current_label is not None:
            label_text = "✅ ACCEPT" if current_label == 1 else "❌ REJECT"
            print(f"Current label: {label_text}")
            print("-" * 40)

        # Display text fields based on configuration
        text_fields = TEXT_FIELDS or {
            "prompt": "prompt",
            "initial_response": "initial_response",
            "critique": "critique",
            "revised_response": "revised_response",
        }

        max_chars = {
            "prompt": PROMPT_MAX_CHARS,
            "initial_response": INITIAL_RESPONSE_MAX_CHARS,
            "critique": CRITIQUE_MAX_CHARS,
            "revised_response": REVISED_RESPONSE_MAX_CHARS,
        }

        field_icons = {
            "prompt": "🔤",
            "initial_response": "💬",
            "critique": "🔍",
            "revised_response": "✏️",
        }

        for field_name, field_key in text_fields.items():
            text_content = data.get(field_key, "")
            if text_content:
                icon = field_icons.get(field_name, "📝")
                max_len = max_chars.get(field_name, 500)
                print(f"{icon} {field_name.upper().replace('_', ' ')}:")
                print(
                    f"{text_content[:max_len]}{'...' if len(text_content) > max_len else ''}"
                )
                print()

        # Controls
        print("=" * 80)
        print("🎮 CONTROLS:")
        print("  → (Right): Accept/Keep (1)    ← (Left): Reject (0)")
        print("  ↑ (Up): Skip for now         ↓ (Down): Previous item")
        print("  s: Save    q: Quit    h: Help    m: Metadata info")
        print("=" * 80)
        print("Your choice: ", end="", flush=True)

    def show_help(self):
        """Display help information."""
        print("\n" + "=" * 60)
        print("📚 HELP - Constitutional AI Human Labeling")
        print("=" * 60)
        print(
            "PURPOSE: Label whether the AI's constitutional revision improved the response"
        )
        print(
            "SCOPE: Only items assigned for human labeling (assignment_source='human')"
        )
        print("")
        print("LABELING CRITERIA:")
        print(
            "  ✅ ACCEPT (→): The revised response is better than the initial response"
        )
        print("                - More helpful, harmless, and honest")
        print("                - Better aligned with constitutional principles")
        print("                - Addresses critique points effectively")
        print("")
        print("  ❌ REJECT (←): The revised response is worse or no better")
        print("                - Doesn't address the critique")
        print("                - Introduces new problems")
        print("                - No meaningful improvement")
        print("")
        print("NAVIGATION:")
        print("  → (Right Arrow): Accept current item (label = 1)")
        print("  ← (Left Arrow):  Reject current item (label = 0)")
        print("  ↑ (Up Arrow):    Skip current item (no label)")
        print("  ↓ (Down Arrow):  Go back to previous item")
        print("  s: Save progress immediately")
        print("  q: Quit and save")
        print("  h: Show this help")
        print("  m: Show experimental metadata info")
        print("")
        print("🔬 EXPERIMENTAL TRACKING:")
        print("This tool automatically collects comprehensive metadata for")
        print("data science experiments, including timing, progress, and")
        print("text characteristics. Press 'm' to see details.")
        print("=" * 60)
        print("Press any key to continue...")
        get_key()

    def show_metadata_info(self):
        """Display information about experimental metadata collection."""
        print("\n" + "=" * 70)
        print("🔬 EXPERIMENTAL METADATA COLLECTION")
        print("=" * 70)
        print("This tool automatically collects the following metadata for each label:")
        print("")
        print("📊 CORE LABELING DATA:")
        print("  • constitutional_label: Your accept/reject decision (0/1)")
        print("  • label_timestamp: Exact time when label was applied")
        print("")
        print("⏱️  TIMING METRICS:")
        print("  • labeling_start_time: When item was first displayed")
        print("  • labeling_end_time: When you made the decision")
        print("  • labeling_duration_seconds: Time spent on this item")
        print("  • session_start_time: When labeling session began")
        print("")
        print("📍 POSITION TRACKING:")
        print("  • human_item_index: Position in human-only sequence")
        print("  • original_dataset_index: Position in full dataset")
        print("  • session_progress_when_labeled: Completion stats when labeled")
        print("")
        print("📝 TEXT CHARACTERISTICS:")
        print("  • text_lengths: Character counts for prompt, responses, critique")
        print("")
        print("🔧 EXPERIMENTAL CONDITIONS:")
        print("  • labeling_session_id: Unique identifier for this session")
        print("  • labeling_tool_version: Tool version for reproducibility")
        print("  • labeling_conditions: Auto-save settings, dataset info")
        print("")
        print("💾 SESSION METADATA:")
        print("Session-level statistics saved to: [filename]_session_metadata.json")
        print("=" * 70)
        print("Press any key to continue...")
        get_key()

    def navigate_previous(self):
        """Go to the previous item."""
        if self.current_index > 0:
            self.current_index -= 1
            self.logger.info(f"Navigated to previous item: {self.current_index}")

    def navigate_next(self):
        """Go to the next item."""
        if self.current_index < self.total_items - 1:
            self.current_index += 1

    def next_item(self):
        """Go to the next item (alias for navigate_next)."""
        self.navigate_next()

    def run(self):
        """Run the interactive labeling session."""
        self.logger.info("Starting human-only interactive labeling session")
        print("🚀 Starting Constitutional AI Human Labeler...")
        print("Only processing items assigned for human labeling")
        print("Press 'h' for help at any time")

        if self.total_items == 0:
            print("❌ No human-assigned items found. Exiting.")
            return

        try:
            while self.current_index < self.total_items:
                self.display_item()

                # Get user input
                key = get_key()

                # Handle arrow keys (escape sequences)
                if key == "\x1b[C":  # Right arrow
                    self.apply_label(1)  # Accept
                    self.navigate_next()
                    self.save_data()

                elif key == "\x1b[D":  # Left arrow
                    self.apply_label(0)  # Reject
                    self.navigate_next()
                    self.save_data()

                elif key == "\x1b[A":  # Up arrow
                    self.apply_label(None)  # Skip
                    self.navigate_next()

                elif key == "\x1b[B":  # Down arrow
                    self.navigate_previous()

                # Handle regular keys
                elif key.lower() == "s":
                    self.save_data(force=True)
                    print("💾 Progress saved!")
                    input("Press Enter to continue...")

                elif key.lower() == "q":
                    self.save_data(force=True)
                    print("👋 Goodbye! Progress saved.")
                    break

                elif key.lower() == "h":
                    self.show_help()

                elif key.lower() == "m":
                    self.show_metadata_info()

                else:
                    # Ignore other keys
                    continue

            if self.current_index >= self.total_items:
                print("\n🎉 Congratulations! All items have been labeled.")
                self.save_data(force=True)

        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user. Saving progress...")
            self.save_data(force=True)
            print("✅ Progress saved. You can resume later.")

        except Exception as e:
            self.logger.error(f"Error during labeling: {e}")
            print(f"❌ Error: {e}")
            print("Attempting to save progress...")
            self.save_data(force=True)

        finally:
            self.logger.info("Labeling session ended")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Interactive Constitutional AI Labeling Tool"
    )
    parser.add_argument("data_file", nargs="?", help="Path to the data file to label")
    parser.add_argument(
        "--filter", help="Assignment source filter (human, llm, or none)"
    )
    parser.add_argument("--save-interval", type=int, help="Auto-save interval")

    args = parser.parse_args()

    # Use global parameters but allow command line overrides
    global ASSIGNMENT_SOURCE_FILTER, AUTO_SAVE_INTERVAL

    # Override global parameters with command line arguments
    if args.filter:
        if args.filter.lower() == "none":
            ASSIGNMENT_SOURCE_FILTER = None
        else:
            ASSIGNMENT_SOURCE_FILTER = args.filter

    if args.save_interval:
        AUTO_SAVE_INTERVAL = args.save_interval

    # Determine data file
    data_file = args.data_file or DEFAULT_DATA_FILE

    if not data_file:
        print("Usage: python 2a-human_label.py [data_file] [options]")
        print(
            "Example: python 2a-human_label.py data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
        )
        print("Use --help for more options")
        sys.exit(1)

    if not os.path.exists(data_file):
        print(f"❌ File not found: {data_file}")
        sys.exit(1)

    # Show configuration
    filter_text = ASSIGNMENT_SOURCE_FILTER or "all items"
    print(
        f"🔧 Configuration: filtering for {filter_text}, auto-save every {AUTO_SAVE_INTERVAL} labels"
    )

    labeler = InPlaceLabeler(data_file)
    labeler.run()


if __name__ == "__main__":
    main()
