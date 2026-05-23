"""
05_filter_train_subjects.py — Remove training/val subjects from your scan list.

The paper's train/val/test splits are in the repo under datasets/files/.
If you are validating on ADNI data, you MUST filter out subjects the model
was trained on. Otherwise your AUC numbers are meaningless.

Usage:
    python 05_filter_train_subjects.py \
        --repo_dir ./CNN_design_for_AD \
        --your_labels ./your_labels.tsv \
        --output ./your_labels_filtered.tsv

Input TSV must have a 'participant_id' column.
"""

import argparse
import os
import sys

import pandas as pd


def load_repo_split_ids(repo_dir):
    """Load all participant_ids from the repo's train and val splits."""
    files_dir = os.path.join(repo_dir, "datasets", "files")
    ids = set()

    for fname in ["Train_diagnosis_ADNI.tsv", "Val_diagnosis_ADNI.tsv"]:
        path = os.path.join(files_dir, fname)
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        df = pd.read_csv(path, sep="\t")
        if "participant_id" in df.columns:
            ids.update(df["participant_id"].unique())
            print(f"  {fname}: {df['participant_id'].nunique()} unique subjects")

    return ids


def main():
    parser = argparse.ArgumentParser(description="Filter out training subjects")
    parser.add_argument("--repo_dir", required=True, help="Path to cloned CNN_design_for_AD repo")
    parser.add_argument("--your_labels", required=True, help="Your labels TSV (must have participant_id)")
    parser.add_argument("--output", required=True, help="Output filtered TSV")
    args = parser.parse_args()

    print("Loading repo train/val subject IDs...")
    train_val_ids = load_repo_split_ids(args.repo_dir)
    print(f"Total train+val subjects to exclude: {len(train_val_ids)}")

    your_df = pd.read_csv(args.your_labels, sep="\t")
    before = len(your_df)
    before_subj = your_df["participant_id"].nunique()

    filtered = your_df[~your_df["participant_id"].isin(train_val_ids)]
    after = len(filtered)
    after_subj = filtered["participant_id"].nunique()

    removed = before - after
    print(f"\nRows:     {before} -> {after} ({removed} removed)")
    print(f"Subjects: {before_subj} -> {after_subj}")

    if after == 0:
        print("WARNING: All subjects were in the training set. Nothing left to validate on.")
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    filtered.to_csv(args.output, sep="\t", index=False)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()