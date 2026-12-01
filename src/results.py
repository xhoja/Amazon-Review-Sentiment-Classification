"""Shared results format so the final notebook can compare all models automatically.

Every model notebook ends with:
    from src.results import save_results
    save_results("naive_bayes", y_test, y_pred, y_proba, best_params={"alpha": 1.0})

This writes:
    results/<model>.json          -> metrics + chosen hyperparameters
    results/<model>_test_preds.csv -> y_true, y_pred, y_proba (for the combined ROC plot)
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def save_results(model_name, y_true, y_pred, y_proba, best_params=None, notes=""):
    """y_proba = predicted probability of the POSITIVE class (label 1), on the TEST set."""
    RESULTS_DIR.mkdir(exist_ok=True)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": p,
        "recall_weighted": r,
        "f1_weighted": f1,
        "auc": roc_auc_score(y_true, y_proba),
        "n_test": len(y_true),
        "best_params": best_params or {},
        "notes": notes,
    }
    (RESULTS_DIR / f"{model_name}.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "y_proba": y_proba}).to_csv(
        RESULTS_DIR / f"{model_name}_test_preds.csv", index=False
    )
    return metrics


def load_all_results() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*.json"))]
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()
