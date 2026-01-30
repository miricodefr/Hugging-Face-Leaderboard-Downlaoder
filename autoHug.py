# ============================================================
# Imports & Libraries
# ============================================================

import pandas as pd
import re
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
import logging
from datasets import load_dataset
import time
import hashlib
import json
import os

# ============================================================
# Logging Configuration
# ============================================================

# Configure the logging system used throughout the script
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================
# Global Configuration
# ============================================================

# HuggingFace dataset to pull leaderboard information from
DATASET_NAME = "open-llm-leaderboard/contents"

# Interval for continuous monitoring (1 hour)
CHECK_INTERVAL = 3600

# Location to store state data between runs
STATE_FILE = "leaderboard_state.json"

# Output Excel file
OUTPUT_FILENAME = "LLM_Leaderboard_Complete.xlsx"

# Keywords associated with large multilingual model families
BIG_MODELS = [
    "llama", "qwen", "mixtral", "mistral", "gemma", "deepseek",
    "phi", "gpt", "olmo", "falcon", "bloom", "pythia", "yi"
]

# ============================================================
# Leaderboard State Management
# ============================================================

class LeaderboardState:
    """
    Stores and manages information about the last downloaded leaderboard.
    Used to detect changes so we don't regenerate the Excel file unnecessarily.
    """

    def __init__(self, state_file: str = STATE_FILE):
        self.state_file = state_file
        self.state = self._load_state()  # Load state from file

    def _load_state(self) -> Dict[str, Any]:
        """
        Load saved state (hash, entry count, last update time).
        Returns a default state if no file exists.
        """
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load state file: {e}")

        # Default empty state
        return {
            "last_update": None,
            "last_hash": None,
            "entry_count": 0,
            "last_check": None
        }

    def _save_state(self):
        """Save state to JSON file."""
        try:
            with open(self.state_file, 'w') as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save state file: {e}")

    def calculate_hash(self, entries: List[Dict[str, Any]]) -> str:
        """
        Create an MD5 hash of the leaderboard list.
        Used to detect changes.
        """
        try:
            data_str = json.dumps(entries, sort_keys=True, default=str)
            return hashlib.md5(data_str.encode()).hexdigest()
        except Exception as e:
            logger.error(f"Error calculating hash: {e}")
            return ""

    def has_changed(self, entries: List[Dict[str, Any]]) -> bool:
        """
        Checks whether the leaderboard has changed in:
        - Entry count
        - Data content (using hash)
        """
        current_hash = self.calculate_hash(entries)
        current_count = len(entries)

        # First run → always treat as changed
        if self.state["last_hash"] is None:
            logger.info("First run - no previous state to compare")
            return True

        hash_changed = current_hash != self.state["last_hash"]
        count_changed = current_count != self.state["entry_count"]

        # If anything changed → update required
        return hash_changed or count_changed

    def update(self, entries: List[Dict[str, Any]]):
        """Update saved state with new values."""
        self.state["last_update"] = datetime.now().isoformat()
        self.state["last_hash"] = self.calculate_hash(entries)
        self.state["entry_count"] = len(entries)
        self.state["last_check"] = datetime.now().isoformat()
        self._save_state()

    def update_check_time(self):
        """Update only the last_check timestamp."""
        self.state["last_check"] = datetime.now().isoformat()
        self._save_state()

# ============================================================
# Fetch Leaderboard Data
# ============================================================

def fetch_leaderboard_data() -> List[Dict[str, Any]]:
    """
    Primary method for downloading leaderboard content from HuggingFace.
    Returns a list of row dictionaries.
    """
    try:
        logger.info("Downloading leaderboard data from HuggingFace...")
        dataset = load_dataset(DATASET_NAME, split="train", trust_remote_code=True)

        if not dataset:
            logger.warning("Dataset returned no entries")
            return []

        return [dict(item) for item in dataset]

    except Exception as e:
        logger.error(f"Failed to fetch leaderboard (primary method): {e}")
        logger.info("Trying fallback method...")
        return fetch_leaderboard_data_fallback()


def fetch_leaderboard_data_fallback() -> List[Dict[str, Any]]:
    """
    Secondary download method using HTTP requests.
    This is used if the datasets library fails.
    """
    try:
        import requests

        alternative_datasets = [
            "open-llm-leaderboard/contents",
            "open-llm-leaderboard/results",
        ]

        # Try each dataset path until one works
        for dataset_path in alternative_datasets:
            try:
                logger.info(f"Trying dataset: {dataset_path}")
                api_url = (
                    "https://datasets-server.huggingface.co/rows?"
                    f"dataset={dataset_path}&config=default&split=train&offset=0&length=10000"
                )

                resp = requests.get(api_url, timeout=30)
                resp.raise_for_status()

                rows = resp.json().get("rows", [])
                if rows:
                    return [row["row"] for row in rows]

            except Exception:
                continue

        logger.error("Fallback methods failed")
        return []

    except Exception as e:
        logger.error(f"Fallback method crashed: {e}")
        return []

# ============================================================
# Detection Functions
# ============================================================

def detect_greek(name: str, base: str, type_field: str, model_type: str = "") -> Tuple[str, str]:
    """
    Attempts to determine if a model likely supports Greek text.
    Returns:
    - "Yes", "No", "Likely", "Maybe", or "Unknown"
    - Reason string
    """
    try:
        text = f"{name} {base} {type_field} {model_type}".lower()

        # Direct Greek mentions
        if "greek" in text:
            if "no greek" in text or "not greek" in text:
                return "No", "Explicitly says no Greek"
            return "Yes", "Explicit Greek support"

        # Large multilingual family
        if any(model in text for model in BIG_MODELS):
            return "Likely", "Large multilingual model family"

        # Multilingual keywords
        if any(keyword in text for keyword in ["multilingual", "polyglot", "xlm", "mbert"]):
            return "Likely", "Multilingual model"

        return "Unknown", "No multilingual evidence"

    except Exception:
        return "Unknown", "Detection error"


def detect_training_method(type_field: Optional[str], name: str = "") -> str:
    """
    Identify what kind of training/fine-tuning method the model used.
    Searches for RLHF, DPO, ORPO, SFT, etc.
    """
    try:
        text = f"{type_field or ''} {name or ''}".lower()

        methods = [
            ("rlhf", "RLHF"),
            ("dpo", "DPO"),
            ("orpo", "ORPO"),
            ("cpo", "CPO"),
            ("kto", "KTO"),
            ("ipo", "IPO"),
            ("sft", "Supervised Fine-Tuning"),
            ("ift", "Instruction Fine-Tuning"),
            ("distill", "Knowledge Distillation"),
            ("pretrain", "Pretrained Only"),
            ("merge", "Model Merging"),
            ("moe", "Mixture of Experts"),
        ]

        detected = [label for key, label in methods if key in text]

        if detected:
            return " + ".join(detected)

        if "fine" in text and "tun" in text:
            return "Fine-Tuned (Unspecified)"

        return "Unknown"

    except Exception:
        return "Unknown"


def detect_use_cases(name: str, type_field: str, architecture: str = "") -> List[str]:
    """
    Guess the intended purpose(s) of the model:
    Chat, coding, math, medical, vision, long context, etc.
    """
    try:
        text = f"{name} {type_field} {architecture}".lower()
        cases = []

        if "chat" in text or "assistant" in text:
            cases.append("Chat/Assistant")

        if any(k in text for k in ["vision", "multimodal", "vlm"]):
            cases.append("Vision/Multimodal")

        if any(k in text for k in ["code", "coder"]):
            cases.append("Coding")

        if any(k in text for k in ["math", "reasoning"]):
            cases.append("Math/Reasoning")

        if "medical" in text or "clinical" in text:
            cases.append("Medical/Healthcare")

        if "legal" in text:
            cases.append("Legal")

        if "finance" in text:
            cases.append("Finance")

        if "embed" in text or "retrieval" in text:
            cases.append("Embedding/Retrieval")

        if "long" in text or "128k" in text:
            cases.append("Long Context")

        return cases or ["General Purpose"]

    except Exception:
        return ["Unknown"]


def safe_get(data: Dict[str, Any], *keys: str, default: Any = "") -> Any:
    """
    Safely extract a value from a dict using multiple possible keys.
    Returns default if none found.
    """
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default

# ============================================================
# Build DataFrame
# ============================================================

def build_dataframe(entries: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert raw leaderboard JSON into a structured pandas DataFrame.
    Includes automatic detection of training method, Greek support, and use cases.
    """
    rows = []
    all_keys = set().union(*(entry.keys() for entry in entries))

    for idx, entry in enumerate(entries, 1):

        name = safe_get(entry, "fullname", "model", "Model", "model_name", "Eval_name")
        if not name:
            continue  # Skip invalid rows

        model_type = safe_get(entry, "Type", "type", "model_type")
        architecture = safe_get(entry, "Architecture", "architecture")
        base_model = safe_get(entry, "Base Model", "base_model", "base")

        # Apply detection
        training_method = detect_training_method(model_type, name)
        use_cases = detect_use_cases(name, model_type, architecture)
        greek_status, greek_reason = detect_greek(name, base_model, model_type)

        # Compose row
        row = {
            "Eval_name": name,
            "Model_Link": f"https://huggingface.co/{name}",
            "Training_Method": training_method,
            "Use_Cases": ", ".join(use_cases),
            "Greek Support": greek_status,
            "Greek Support Reason": greek_reason,
            "Trained_For_Chat": "Yes" if "Chat/Assistant" in use_cases else "No",
            "Trained_For_Vision": "Yes" if "Vision/Multimodal" in use_cases else "No",
            "Trained_For_Coding": "Yes" if "Coding" in use_cases else "No",
            "Has_Long_Context": "Yes" if "Long Context" in use_cases else "No",
        }

        # Add all other raw fields
        for key in all_keys:
            if key not in row and key in entry:
                value = entry[key]
                if value is not None:
                    row[key] = value

        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# Save to Excel
# ============================================================

def save_to_excel(df: pd.DataFrame, filename: str = OUTPUT_FILENAME) -> Optional[str]:
    """
    Save the DataFrame to an Excel file.
    Automatically resizes column widths.
    """
    if df.empty:
        logger.error("Cannot save empty DataFrame")
        return None

    try:
        if not filename.endswith(".xlsx"):
            filename += ".xlsx"

        with pd.ExcelWriter(filename, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Leaderboard")

            sheet = writer.sheets["Leaderboard"]

            # Auto-adjust column width
            for column in sheet.columns:
                max_len = max(len(str(cell.value)) for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = min(max_len + 2, 50)

        logger.info(f"Saved Excel file: {filename}")
        return filename

    except Exception as e:
        logger.error(f"Failed to save Excel: {e}")
        return None

# ============================================================
# Statistics Display
# ============================================================

def display_statistics(df: pd.DataFrame):
    """
    Logs summary statistics such as Greek support distribution,
    training method popularity, etc.
    """
    logger.info("=" * 70)
    logger.info("DATA SUMMARY")
    logger.info("=" * 70)

    # Greek support summary
    greek_counts = df["Greek Support"].value_counts()
    for label, count in greek_counts.items():
        logger.info(f"Greek {label}: {count}")

    # Training methods summary
    if "Training_Method" in df:
        logger.info("\nTraining Methods (Top 5):")
        logger.info(df["Training_Method"].value_counts().head(5))

# ============================================================
# Update Cycle
# ============================================================

def check_and_update() -> bool:
    """
    Fetches leaderboard, checks for changes, updates Excel if needed.
    Returns True on success.
    """
    state = LeaderboardState()

    try:
        entries = fetch_leaderboard_data()
        if not entries:
            return False

        if state.has_changed(entries):
            logger.info("Changes detected → Updating Excel")

            df = build_dataframe(entries)
            save_to_excel(df)
            display_statistics(df)

            state.update(entries)
        else:
            logger.info("No changes detected")
            state.update_check_time()

        return True

    except Exception as e:
        logger.error(f"Update cycle error: {e}")
        return False

# ============================================================
# Continuous Monitoring Loop
# ============================================================

def run_continuous_monitoring():
    """
    Runs check_and_update() every hour until user stops it.
    """
    logger.info("Starting continuous monitoring...")
    check_and_update()

    try:
        while True:
            time.sleep(CHECK_INTERVAL)
            check_and_update()

    except KeyboardInterrupt:
        logger.info("Monitoring stopped.")

# ============================================================
# Interactive Menu System
# ============================================================

def display_menu():
    """Print menu options for user."""
    print("\n" + "=" * 70)
    print(" LLM LEADERBOARD SCRAPER")
    print("=" * 70)
    print("1) Continuous Monitoring")
    print("2) One-Time Download")
    print("0) Exit")
    print("=" * 70)


def get_user_choice() -> str:
    """Request user input until a valid choice is entered."""
    while True:
        choice = input("Enter option: ").strip()
        if choice in ["0", "1", "2"]:
            return choice
        print("Invalid choice.")


def run_option_1():
    """Run continuous monitoring."""
    input("Press ENTER to start monitoring...")
    run_continuous_monitoring()


def run_option_2():
    """Single download and update."""
    check_and_update()
    input("Press ENTER to return to menu...")


# ============================================================
# Main Execution
# ============================================================

def main():
    """Main program loop showing the menu repeatedly."""
    try:
        while True:
            display_menu()
            choice = get_user_choice()

            if choice == "1":
                run_option_1()
            elif choice == "2":
                run_option_2()
            else:
                print("Goodbye!")
                break

    except KeyboardInterrupt:
        print("\nProgram interrupted.")


if __name__ == "__main__":
    main()
