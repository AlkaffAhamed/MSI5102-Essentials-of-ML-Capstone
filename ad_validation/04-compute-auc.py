"""
04_compute_auc.py — Compute per-class AUC from inference results.

Compares against the paper's reported NACC external validation numbers:
    CN vs rest:  0.8512
    MCI vs rest: 0.6245
    AD vs rest:  0.8921

Usage:
    python 04_compute_auc.py --results ./results/inference_results.csv

Requires: the results CSV must have columns 'label', 'p_cn', 'p_mci', 'p_ad'.
Rows without a label are skipped.
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


PAPER_AUC = {
    "CN vs rest": 0.8512,
    "MCI vs rest": 0.6245,
    "AD vs rest": 0.8921,
}


def compute_metrics(df):
    """Compute AUC and classification metrics."""
    label_map = {"CN": 0, "MCI": 1, "AD": 2}
    df = df[df["label"].isin(label_map.keys())].copy()

    if len(df) == 0:
        print("No labelled rows found. Cannot compute AUC.")
        sys.exit(1)

    y_true = df["label"].map(label_map).values
    y_pred = df["pred"].map(label_map).values
    p_cn = df["p_cn"].values
    p_mci = df["p_mci"].values
    p_ad = df["p_ad"].values

    print(f"Labelled scans: {len(df)}")
    print(f"  CN:  {(y_true == 0).sum()}")
    print(f"  MCI: {(y_true == 1).sum()}")
    print(f"  AD:  {(y_true == 2).sum()}")
    print()

    # Per-class AUC (one-vs-rest)
    results = {}
    for cls_name, cls_idx, probs in [
        ("CN vs rest", 0, p_cn),
        ("MCI vs rest", 1, p_mci),
        ("AD vs rest", 2, p_ad),
    ]:
        binary_true = (y_true == cls_idx).astype(int)
        if binary_true.sum() == 0 or binary_true.sum() == len(binary_true):
            print(f"  {cls_name}: SKIP (only one class present)")
            continue
        auc = roc_auc_score(binary_true, probs)
        paper_val = PAPER_AUC[cls_name]
        delta = auc - paper_val
        results[cls_name] = auc
        print(f"  {cls_name}:  AUC = {auc:.4f}  (paper: {paper_val:.4f}, delta: {delta:+.4f})")

    print()

    # Overall metrics
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print()

    # Confusion matrix
    print("Confusion matrix (rows=true, cols=predicted):")
    print("         CN   MCI   AD")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    for i, name in enumerate(["CN ", "MCI", "AD "]):
        print(f"  {name}  {cm[i][0]:5d} {cm[i][1]:5d} {cm[i][2]:5d}")
    print()

    # Classification report
    print("Per-class report:")
    print(classification_report(y_true, y_pred, target_names=["CN", "MCI", "AD"]))

    return results


def main():
    parser = argparse.ArgumentParser(description="Compute AUC from inference results")
    parser.add_argument("--results", required=True, help="Path to inference_results.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.results)

    required_cols = {"label", "p_cn", "p_mci", "p_ad", "pred"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"Missing columns in results CSV: {missing}")
        sys.exit(1)

    metrics = compute_metrics(df)

    # Verdict
    print("=" * 50)
    if not metrics:
        print("Could not compute AUC. Check your labels.")
    else:
        all_close = all(
            abs(metrics.get(k, 0) - v) < 0.05 for k, v in PAPER_AUC.items()
        )
        if all_close:
            print("PASS: AUCs are within 5 percentage points of the paper.")
        else:
            print("WARN: AUCs differ from the paper by more than 5pp.")
            print("Most likely causes:")
            print("  1. Preprocessing mismatch (check Clinica t1-volume output)")
            print("  2. Different cohort (paper numbers are on NACC external set)")
            print("  3. Scan quality or population differences")


if __name__ == "__main__":
    main()