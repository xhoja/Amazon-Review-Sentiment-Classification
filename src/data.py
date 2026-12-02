"""Shared data utilities. EVERY notebook must load data through this module.

Why: all models must be trained/evaluated on the *same* train/val/test split,
otherwise the final comparison (NB vs LR vs SVM vs LSTM vs BERT) is not fair.
The split is generated once and frozen to CSV in data/splits/ (committed to git),
so it is identical on every machine regardless of library versions.

Usage (from a notebook in notebooks/):
    import sys; sys.path.append("..")
    from src.data import load_splits
    train, val, test = load_splits()
"""

from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "Amazon_Dataset.csv"
SPLIT_DIR = ROOT / "data" / "splits"

RANDOM_STATE = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

HTML_TAG = re.compile(r"<[^>]+>")


def clean_html(text: str) -> str:
    """Replace HTML tags with a space, then collapse repeated whitespace.

    Tags only (requirement 2, same regex as Lecture 4 slide 74). The splits use the
    full cleaning in src/preprocess.clean_text (tags + entities + missing spaces).
    """
    text = HTML_TAG.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_raw() -> pd.DataFrame:
    """Original dataset, untouched (columns: text, label)."""
    return pd.read_csv(RAW_PATH)


def load_clean() -> pd.DataFrame:
    """Dataset after src.preprocess.clean_text (HTML tags and entities removed, missing
    spaces after sentence punctuation fixed). Keeps the original text in `text_raw`."""
    from src.preprocess import clean_text
    df = load_raw()
    df["text_raw"] = df["text"]
    df["text"] = df["text"].apply(clean_text)
    return df


def make_splits(overwrite: bool = False) -> None:
    """Create the stratified 70/15/15 split once and save it to data/splits/.

    Row assignment depends only on the labels and RANDOM_STATE, not on the text, so
    regenerating after a cleaning change keeps exactly the same rows in each split.
    """
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    if (SPLIT_DIR / "test.csv").exists() and not overwrite:
        print("Splits already exist - not overwriting. Use overwrite=True to force.")
        return

    df = load_clean()
    train, temp = train_test_split(
        df, test_size=VAL_FRAC + TEST_FRAC, stratify=df["label"], random_state=RANDOM_STATE
    )
    val, test = train_test_split(
        temp, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
        stratify=temp["label"], random_state=RANDOM_STATE,
    )
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(SPLIT_DIR / f"{name}.csv", index_label="orig_index")
        print(f"{name:5s}: {len(part):4d} rows | label counts {part['label'].value_counts().to_dict()}")


def load_splits():
    """Return (train, val, test) DataFrames with columns: orig_index, text, label, text_raw."""
    return tuple(pd.read_csv(SPLIT_DIR / f"{n}.csv") for n in ("train", "val", "test"))


if __name__ == "__main__":
    make_splits()
