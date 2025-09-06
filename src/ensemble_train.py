"""
src/ensemble_train.py
Εκπαιδεύει ένα ensemble model (stacking) με Ridge + SGD + LLM.

Pipeline:
1. Φόρτωσε Mercari dataset (ή demo).
2. Κόψε σε train / val / test (60/20/20).
3. Εκπαίδευσε Ridge + SGD στο train.
4. Πάρε Ridge + SGD προβλέψεις στο validation set.
5. Κάλεσε LLM για να πάρεις προβλέψεις στο validation set.
6. Εκπαίδευσε Linear Regression meta-model με inputs = [ridge, sgd, llm] και target = price.
7. Σώσε βάρη σε ensemble_weights.json.
8. Υπολόγισε performance στο test set (base models + LLM + ensemble).
"""

from __future__ import annotations
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.models.llm_price import finetuned_llm_predict_price
from src.data import load_mercari_dataset
from src.models.linear import make_tfidf_ridge, make_tfidf_sgd
from src.models.llm_price import ollama_predict_price
from src.utils import rmse, mae, save_models


def build_arg_parser():
    p = argparse.ArgumentParser(description="Train ensemble weights with stacking (Ridge+SGD+LLM)")
    p.add_argument("--dataset", type=str, default="mercari",
                   help="Dataset to use: 'mercari' (default) or 'demo'.")
    p.add_argument("--data-path", type=str, default="data/raw/train.tsv",
                   help="Path to Mercari dataset (TSV/CSV).")
    p.add_argument("--n-rows", type=int, default=5000,
                   help="Subset of rows for faster training (LLM is slow).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ngram-min", type=int, default=1)
    p.add_argument("--ngram-max", type=int, default=2)
    p.add_argument("--max-features", type=int, default=20000)
    p.add_argument("--min-df", type=int, default=5)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--outdir", type=str, default="models")
    return p


def train_and_stack(args):
    # 1) Φόρτωσε δεδομένα
    df = load_mercari_dataset(args.data_path, n_rows=args.n_rows)

    # 2) Train/Val/Test split
    df_train, df_temp = train_test_split(df, test_size=0.4, random_state=args.seed)
    df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=args.seed)

    X_train, y_train = df_train["text"], df_train["price"]
    X_val, y_val = df_val["text"], df_val["price"]
    X_test, y_test = df_test["text"], df_test["price"]

    # 3) Φτιάξε pipelines Ridge + SGD
    ridge = make_tfidf_ridge(
        ngram_range=(args.ngram_min, args.ngram_max),
        max_features=args.max_features,
        min_df=args.min_df,
        alpha=args.alpha,
    )
    sgd = make_tfidf_sgd(
        ngram_range=(args.ngram_min, args.ngram_max),
        max_features=args.max_features,
        min_df=args.min_df,
        alpha=0.0003,
        l1_ratio=0.15,
    )

    models = {"ridge": ridge, "sgd": sgd}

    # 4) Εκπαίδευση base models
    for name, model in models.items():
        print(f"Training {name.upper()}...")
        model.fit(X_train, y_train)

    # 5) Validation predictions για Ridge + SGD
    val_preds_ridge = models["ridge"].predict(X_val)
    val_preds_sgd = models["sgd"].predict(X_val)

    # 6) Validation predictions για LLM (ΠΡΟΣΟΧΗ: αργό)
    print("Querying LLM for validation set...")
    val_preds_llm = []
    for title, desc in zip(df_val["title"], df_val["description"]):
        try:
            pred = finetuned_llm_predict_price(title, desc)
            val_preds_llm.append(pred)
        except Exception as e:
            print("⚠️ LLM failed, using 0. Reason:", e)
            val_preds_llm.append(0.0)
    val_preds_llm = np.array(val_preds_llm, dtype=float)

    # 7) Εκπαίδευσε meta-model
    val_features = np.column_stack([val_preds_ridge, val_preds_sgd, val_preds_llm])
    meta = LinearRegression()
    meta.fit(val_features, y_val)

    weights = meta.coef_ / meta.coef_.sum()
    weights_dict = {
        "ridge": float(weights[0]),
        "sgd": float(weights[1]),
        "llm": float(weights[2]),
    }

    # 8) Αξιολόγηση σε test set
    test_preds_ridge = models["ridge"].predict(X_test)
    test_preds_sgd = models["sgd"].predict(X_test)

    test_preds_llm = []
    for title, desc in zip(df_test["title"], df_test["description"]):
        try:
            pred = ollama_predict_price(title, desc, model="llama3.2:3b")
            test_preds_llm.append(pred)
        except Exception:
            test_preds_llm.append(0.0)
    test_preds_llm = np.array(test_preds_llm, dtype=float)

    test_features = np.column_stack([test_preds_ridge, test_preds_sgd, test_preds_llm])
    test_preds_stack = meta.predict(test_features)

    metrics = {
        "ridge": {"rmse": rmse(y_test, test_preds_ridge), "mae": mae(y_test, test_preds_ridge)},
        "sgd": {"rmse": rmse(y_test, test_preds_sgd), "mae": mae(y_test, test_preds_sgd)},
        "llm": {"rmse": rmse(y_test, test_preds_llm), "mae": mae(y_test, test_preds_llm)},
        "ensemble": {"rmse": rmse(y_test, test_preds_stack), "mae": mae(y_test, test_preds_stack)},
    }

    # 9) Αποθήκευση
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_models(models, outdir)

    weights_path = outdir / "ensemble_weights.json"
    with weights_path.open("w", encoding="utf-8") as f:
        json.dump({"timestamp": datetime.utcnow().isoformat(),
                   "weights": weights_dict,
                   "metrics": metrics}, f, indent=2)

    print("\n=== Ensemble training complete ===")
    for name, m in metrics.items():
        print(f"{name.upper():<8} -> RMSE: {m['rmse']:.2f} | MAE: {m['mae']:.2f}")
    print("Saved ensemble weights to:", weights_path.resolve())

    return weights_dict, metrics


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    train_and_stack(args)


if __name__ == "__main__":
    main()
