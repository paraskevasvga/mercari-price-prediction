"""
src/evaluate.py
Επίσημο CLI για ΑΞΙΟΛΟΓΗΣΗ ήδη εκπαιδευμένων μοντέλων.

Νέο:
- Υποστήριξη για demo + Mercari datasets.
- Δυνατότητα επιλογής ποιο μοντέλο θα φορτώσεις (ridge, sgd ή άλλο .joblib).
- Γράφει ξεχωριστά CSV/JSON για κάθε αξιολόγηση.

Παράδειγμα:
    python -m src.evaluate \
      --dataset mercari \
      --model-path models/ridge.joblib \
      --metrics-json models/metrics_mercari.json \
      --prefer-metrics-config \
      --outdir models \
      --preds-filename predictions_ridge.csv \
      --eval-filename eval_ridge.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import make_demo_df, load_mercari_dataset, train_test_split_data
from src.utils import rmse, mae, load_model


# ---------------------------
# CLI parser
# ---------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a saved model on demo or Mercari dataset")

    # Dataset επιλογή
    p.add_argument("--dataset", type=str, choices=["demo", "mercari"], default="demo",
                   help="Ποιο dataset θα χρησιμοποιήσεις (demo ή mercari).")

    # Dataset params
    p.add_argument("--n-rows", type=int, default=None,
                   help="Αριθμός γραμμών για φόρτωμα (μόνο για mercari).")

    # Paths
    p.add_argument("--model-path", type=str, required=True,
                   help="Διαδρομή στο αποθηκευμένο pipeline (.joblib).")
    p.add_argument("--metrics-json", type=str, default=str(Path("models") / "metrics.json"),
                   help="Διαδρομή στο metrics.json του training (για να πάρουμε seed/test_size).")

    # Config επιλογή
    p.add_argument("--prefer-metrics-config", action="store_true",
                   help="Αν δοθεί, θα προτιμήσει seed/test_size από το metrics.json (αν υπάρχει).")

    # Αν ΔΕΝ θες να διαβάσεις από metrics.json, δώσε τα εδώ
    p.add_argument("--test-size", type=float, default=0.4,
                   help="Ποσοστό TEST split (αν δεν διαβαστεί από metrics.json).")
    p.add_argument("--seed", type=int, default=42,
                   help="Τυχαίος σπόρος (αν δεν διαβαστεί από metrics.json).")

    # Έξοδοι αξιολόγησης
    p.add_argument("--outdir", type=str, default="models",
                   help="Φάκελος για αποθήκευση αποτελεσμάτων αξιολόγησης.")
    p.add_argument("--preds-filename", type=str, default="predictions.csv",
                   help="CSV με αναλυτικές προβλέψεις TEST set.")
    p.add_argument("--eval-filename", type=str, default="eval.json",
                   help="JSON με σύνοψη αξιολόγησης.")

    return p


# ---------------------------
# Helpers
# ---------------------------
def load_config_from_metrics(metrics_path: Path) -> dict | None:
    if not metrics_path.exists():
        return None
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        return {
            "test_size": float(cfg.get("test_size", 0.4)),
            "seed": int(cfg.get("seed", 42)),
        }
    except Exception:
        return None


def safe_pct_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    eps = 1e-8
    denom = np.maximum(np.abs(y_true), eps)
    return 100.0 * np.abs(y_true - y_pred) / denom


# ---------------------------
# Core evaluation
# ---------------------------
def evaluate(args: argparse.Namespace) -> dict:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Φόρτωσε dataset
    if args.dataset == "demo":
        df = make_demo_df()
    else:
        df = load_mercari_dataset("data/raw/train.tsv", n_rows=args.n_rows)

    # 2) Seed / test_size
    test_size = args.test_size
    seed = args.seed
    metrics_cfg = None

    metrics_path = Path(args.metrics_json)
    if args.prefer_metrics_config:
        metrics_cfg = load_config_from_metrics(metrics_path)
        if metrics_cfg is not None:
            test_size = metrics_cfg["test_size"]
            seed = metrics_cfg["seed"]

    # 3) Split
    X_train, X_test, y_train, y_test = train_test_split_data(df, test_size=test_size, seed=seed)

    # 4) Φόρτωσε μοντέλο
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    pipe = load_model(model_path)

    # 5) Predict
    y_pred = pipe.predict(X_test)

    # 6) Μετρικές
    eval_rmse = rmse(y_test, y_pred)
    eval_mae = mae(y_test, y_pred)

    # 7) Predictions CSV
    y_true_arr = np.asarray(y_test, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true_arr - y_pred_arr)
    pct_err = safe_pct_error(y_true_arr, y_pred_arr)

    pred_df = pd.DataFrame({
        "text": X_test.values,
        "true": y_true_arr,
        "pred": y_pred_arr,
        "abs_error": abs_err,
        "pct_error": pct_err,
    })

    preds_path = outdir / args.preds_filename
    pred_df.to_csv(preds_path, index=False, encoding="utf-8")

    # 8) Eval JSON
    result = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "dataset": args.dataset,
        "config_used": {
            "test_size": test_size,
            "seed": seed,
            "source": "metrics.json" if (args.prefer_metrics_config and metrics_cfg is not None) else "cli_flags",
        },
        "inputs": {
            "model_path": str(model_path.resolve()),
            "metrics_json": str(metrics_path.resolve()),
        },
        "metrics": {
            "rmse": float(eval_rmse),
            "mae": float(eval_mae),
        },
        "artifacts": {
            "predictions_csv": str(preds_path.resolve()),
        },
    }

    eval_path = outdir / args.eval_filename
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


# ---------------------------
# Entry point
# ---------------------------
def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    res = evaluate(args)

    print("\n=== Evaluation complete ===")
    print(f"Dataset: {args.dataset}")
    print(f"Model  : {args.model_path}")
    print(f"RMSE: {res['metrics']['rmse']:.4f} | MAE: {res['metrics']['mae']:.4f}")
    print(f"Predictions CSV: {res['artifacts']['predictions_csv']}")
    print(f"Eval JSON      : {Path(args.outdir, args.eval_filename).resolve()}")


if __name__ == "__main__":
    main()
