from __future__ import annotations
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

from src.features import build_text

# -------------------------
# DEMO DATASET (5 γραμμές)
# -------------------------
def make_demo_df() -> pd.DataFrame:
    """
    Δημιουργεί ένα μικρό DataFrame με 5 γραμμές (demo).
    Χρήσιμο για δοκιμές και γρήγορα tests.
    """
    data = {
        "title": [
            "Apple iPhone 12 128GB used",
            "Nike Air Max sneakers new",
            "Wooden chair vintage",
            "Sony WH-1000XM4 headphones",
            "LEGO Star Wars set",
        ],
        "description": [
            "Good condition, slight scratches",
            "Brand new in box",
            "Some wear, solid wood",
            "Noise cancelling, like new",
            "Complete set, rare",
        ],
        "price": [420.0, 120.0, 60.0, 220.0, 180.0],
    }

    df = pd.DataFrame(data)
    df["text"] = [build_text(t, d) for t, d in zip(df["title"], df["description"])]
    return df


# -------------------------
# MERCARI DATASET
# -------------------------
def load_mercari_dataset(path: str | Path, n_rows: int | None = None) -> pd.DataFrame:
    """
    Φορτώνει το Mercari dataset από CSV/TSV.
    
    Args:
        path: το path του αρχείου (π.χ. data/raw/train.tsv)
        n_rows: αν θέλουμε μόνο subset (για δοκιμές).
    Returns:
        DataFrame με στήλες [title, description, price, text].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    # Αν το αρχείο τελειώνει σε .tsv, διάβασε με tab separator
    if path.suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", nrows=n_rows)
    else:
        df = pd.read_csv(path, nrows=n_rows)

    # Κρατάμε μόνο τις βασικές στήλες
    df = df.rename(columns={
        "name": "title",
        "item_description": "description",
    })

    # Drop NaN descriptions
    df = df.dropna(subset=["description", "price"])

    # Κατασκευάζουμε text = title + description
    df["text"] = [build_text(t, d) for t, d in zip(df["title"], df["description"])]

    return df[["title", "description", "price", "text"]]


# -------------------------
# SPLIT
# -------------------------
def train_test_split_data(
    df: pd.DataFrame,
    test_size: float = 0.4,
    seed: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Κόβει το DataFrame σε TRAIN/TEST σύνολα.
    - X_train: 'text' για εκπαίδευση
    - y_train: 'price' για εκπαίδευση
    - X_test: 'text' για τελικό έλεγχο
    - y_test: 'price' για τελικό έλεγχο
    """
    X = df["text"]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
    )

    return X_train, X_test, y_train, y_test


