"""
src/models/ensemble.py
Απλές βοηθητικές για ensemble συνδυασμό προβλέψεων.
"""

from __future__ import annotations
from typing import Dict, Sequence
import numpy as np

def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """
    Παίρνει dict με βάρη {όνομα_μοντέλου: βάρος} και τα κανονικοποιεί ώστε να αθροίζουν σε 1.
    Αν όλα μηδέν -> μοιράζει ομοιόμορφα.
    """
    keys = list(weights.keys())
    vals = np.array([float(weights[k]) for k in keys], dtype=float)
    s = vals.sum()
    if s <= 0:
        vals = np.ones_like(vals) / len(vals)
    else:
        vals = vals / s
    return {k: float(v) for k, v in zip(keys, vals)}

def weighted_ensemble(preds: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    """
    preds: dict {όνομα_μοντέλου: vector προβλέψεων}
    weights: dict {όνομα_μοντέλου: βάρος}
    Επιστρέφει: 1D numpy array με την τελική πρόβλεψη (weighted sum).
    """
    w = normalize_weights(weights)
    # Ευθυγραμμίζουμε στη βάση των keys που υπάρχουν στα preds
    common = [k for k in w.keys() if k in preds]
    if not common:
        raise ValueError("No overlapping models between preds and weights.")
    stacked = np.vstack([np.asarray(preds[k], dtype=float) for k in common])  # shape: (M, N)
    w_vec = np.array([w[k] for k in common], dtype=float)                      # shape: (M,)
    return np.dot(w_vec, stacked)                                             # (N,)
