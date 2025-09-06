"""
src/train.py
ΕΠΙΣΗΜΟ training script (CLI) του project.

Τι κάνει:
- Φορτώνει είτε DEMO είτε Mercari dataset (ανάλογα με το flag).
- Κόβει TRAIN/TEST με reproducible τρόπο (seed).
- Φτιάχνει pipelines TF-IDF + Ridge και TF-IDF + SGD.
- Εκπαιδεύει και αξιολογεί (RMSE/MAE) ΚΑΘΕ μοντέλο.
- Αποθηκεύει ΟΛΑ τα μοντέλα (.joblib) και ΜΕΤΡΙΚΕΣ (metrics.json) στον φάκελο outdir.

Πώς το τρέχω:
    python -m src.train --dataset demo
    python -m src.train --dataset mercari --n-rows 50000
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.data import make_demo_df, load_mercari_dataset, train_test_split_data
from src.models.linear import make_tfidf_ridge, make_tfidf_sgd
from src.utils import rmse, mae, save_models


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train TF-IDF models (Ridge, SGD)")

    # --- Dataset επιλογή ---
    p.add_argument("--dataset", type=str, choices=["demo", "mercari"], default="demo",
                   help="Ποιο dataset να χρησιμοποιηθεί (demo ή mercari).")
    p.add_argument("--n-rows", type=int, default=None,
                   help="(ΜΟΝΟ για mercari) Πόσες σειρές να φορτωθούν (για γρήγορα tests).")

    # --- Δεδομένα / split ---
    p.add_argument("--test-size", type=float, default=0.2,
                   help="Ποσοστό που θα πάει στο TEST split (0..1).")
    p.add_argument("--seed", type=int, default=42,
                   help="Τυχαίος σπόρος για reproducible split.")

    # --- TF-IDF hyperparameters ---
    p.add_argument("--ngram-min", type=int, default=1,
                   help="Κατώτερο n στο ngram_range (π.χ. 1).")
    p.add_argument("--ngram-max", type=int, default=2,
                   help="Ανώτερο n στο ngram_range (π.χ. 2 για διλέξεις).")
    p.add_argument("--max-features", type=int, default=20000,
                   help="Μέγιστος αριθμός χαρακτηριστικών TF-IDF (περιορίζει μνήμη/ταχύτητα).")
    p.add_argument("--min-df", type=int, default=1,
                   help="Ελάχιστα έγγραφα στα οποία πρέπει να εμφανίζεται ένας όρος.")

    # --- Ridge hyperparameters ---
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Ισχύς L2 κανονικοποίησης στο Ridge (μεγαλύτερο => πιο 'σφιχτό' μοντέλο).")

    # --- Έξοδοι / αποθήκευση ---
    p.add_argument("--outdir", type=str, default="models",
                   help="Φάκελος όπου θα σωθούν τα μοντέλα και οι μετρικές.")
    p.add_argument("--metrics-filename", type=str, default="metrics.json",
                   help="Όνομα αρχείου JSON για τις μετρικές και το config.")

    return p


def train_and_evaluate(args: argparse.Namespace) -> dict:
    # 1) Δεδομένα
    if args.dataset == "demo":
        df = make_demo_df()
    elif args.dataset == "mercari":
        df = load_mercari_dataset("data/raw/train.tsv", n_rows=args.n_rows)
    else:
        raise ValueError(f"Άγνωστο dataset: {args.dataset}")

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split_data(
        df, test_size=args.test_size, seed=args.seed
    )

    # 3) Ορισμός pipelines
    models = {
        "ridge": make_tfidf_ridge(
            ngram_range=(args.ngram_min, args.ngram_max),
            max_features=args.max_features,
            min_df=args.min_df,
            alpha=args.alpha,
        ),
        "sgd": make_tfidf_sgd(
            ngram_range=(args.ngram_min, args.ngram_max),
            max_features=args.max_features,
            min_df=args.min_df,
            alpha=0.0003,
            l1_ratio=0.15,
        ),
    }

    metrics = {}
    # 4) Εκπαίδευση + μετρικές
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics[name] = {
            "rmse": rmse(y_test, y_pred),
            "mae": mae(y_test, y_pred),
        }

    # 5) Αποθήκευση όλων
    outdir = Path(args.outdir)
    saved_paths = save_models(models, outdir)

    result = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "dataset": args.dataset,
        "config": {
            "test_size": args.test_size,
            "seed": args.seed,
            "ngram_min": args.ngram_min,
            "ngram_max": args.ngram_max,
            "max_features": args.max_features,
            "min_df": args.min_df,
            "alpha": args.alpha,
        },
        "metrics": metrics,
        "artifacts": saved_paths,
    }

    # 6) Γράψε metrics.json
    metrics_path = outdir / args.metrics_filename
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    result = train_and_evaluate(args)

    # Εκτύπωση φιλική
    print(f"\n=== Training complete on dataset: {args.dataset} ===")
    for name, vals in result["metrics"].items():
        print(f"{name.upper():<6} -> RMSE: {vals['rmse']:.2f} | MAE: {vals['mae']:.2f}")
    print("Models saved to :", result["artifacts"])
    print(f"Metrics saved to: {Path(args.outdir, args.metrics_filename).resolve()}")


if __name__ == "__main__":
    main()
