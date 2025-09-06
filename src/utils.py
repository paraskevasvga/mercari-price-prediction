"""
src/utils.py
Βοηθητικά:
- Μετρικές σφάλματος για regression (RMSE, MAE).
- Αποθήκευση/φόρτωση μοντέλου με joblib.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import joblib


def rmse(y_true, y_pred) -> float:
    """
    Root Mean Squared Error = sqrt(mean((y_true - y_pred)^2))
    - Τονίζει περισσότερο τα μεγάλα λάθη (τετράγωνο).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """
    Mean Absolute Error = mean(|y_true - y_pred|)
    - Εύκολα ερμηνεύσιμο: μέσο απόλυτο σφάλμα στην ίδια μονάδα με την τιμή.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def save_models(models: dict, outdir: Path | str) -> dict:
    """
    Αποθηκεύει ΠΟΛΛΑ μοντέλα (dict {name: model}) σε έναν φάκελο.
    - outdir: φάκελος όπου θα μπουν τα .joblib
    Επιστρέφει dict {name: saved_path}.
    """
    out = {}
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        path = outdir / f"{name}.joblib"
        joblib.dump(model, path)
        out[name] = str(path.resolve())
    return out


def load_model(path: Path | str):
    """
    Φορτώνει ΕΝΑ μοντέλο (pipeline) από .joblib αρχείο.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    return joblib.load(p)



def load_models(outdir: Path | str, names: list[str]) -> dict:
    """
    Φορτώνει ΠΟΛΛΑ μοντέλα από φάκελο.
    - names: λίστα ονομάτων (χωρίς .joblib)
    Επιστρέφει dict {name: model}.
    """
    outdir = Path(outdir)
    models = {}
    for name in names:
        path = outdir / f"{name}.joblib"
        models[name] = joblib.load(path)
    return models