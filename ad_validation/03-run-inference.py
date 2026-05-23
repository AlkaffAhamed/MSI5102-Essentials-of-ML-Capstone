"""
03_run_inference.py — Load pretrained model and run inference on scans.

Reproduces the repo's evaluation pipeline:
  1. Builds the model from repo code (NetWork + LinearClassifierAlexNet)
  2. Loads the pretrained checkpoint
  3. Normalises each scan to [0,1], center-crops to 96x96x96
  4. Runs forward pass, records softmax probabilities
  5. Saves results CSV

Usage:
    python 03_run_inference.py \
        --repo_dir ./CNN_design_for_AD \
        --weights  ./CNN_design_for_AD/saved_model/best_model.pth.tar \
        --scan_dir ./scans \
        --labels   ./labels.tsv \
        --output   ./results/inference_results.csv \
        --use_age

    --labels is optional. If provided, must be a TSV with columns:
        participant_id, session_id, diagnosis [, age_rounded]
    The script matches scans to labels by participant_id + session_id
    extracted from the Clinica directory path.

    --use_age adds age encoding. Only use this if the checkpoint was
    trained with use_age=True. The Google Drive checkpoint (widening 8 + age)
    was trained WITH age, so pass --use_age for that one.

    Without --labels, the script runs inference on all scans and outputs
    predicted class probabilities (no AUC computation).
"""

import argparse
import glob
import os
import re
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import time

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ---------------------------------------------------------------------------
# Scan discovery
# ---------------------------------------------------------------------------

def find_nifti_files(scan_dir):
    """Find all .nii/.nii.gz recursively."""
    patterns = ["**/*.nii", "**/*.nii.gz"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(scan_dir, pat), recursive=True))
    return sorted(set(files))


def extract_ids_from_path(filepath):
    """
    Try to extract participant_id and session_id from a Clinica-style path.
    E.g. .../sub-ADNI002S0295/ses-M00/... -> (sub-ADNI002S0295, ses-M00)
    Falls back to (filename_stem, None) if pattern not found.
    """
    parts = filepath.replace("\\", "/").split("/")
    participant_id = None
    session_id = None
    for p in parts:
        if p.startswith("sub-") and participant_id is None:
            participant_id = p
        if p.startswith("ses-") and session_id is None:
            session_id = p
    if participant_id is None:
        stem = os.path.basename(filepath).split(".")[0]
        participant_id = stem
    return participant_id, session_id


# ---------------------------------------------------------------------------
# Preprocessing (matches repo's ADNI_3D dataset)
# ---------------------------------------------------------------------------

def center_crop_4d(img, crop_size=96):
    """
    Center crop a 4D volume (1, D, H, W) to (1, crop_size, crop_size, crop_size).
    Matches the repo's ADNI_3D.centerCrop exactly (adni_3d.py lines 112-121).
    """
    assert img.shape[1] >= crop_size, f"Dim 1 is {img.shape[1]}, need >= {crop_size}"
    assert img.shape[2] >= crop_size, f"Dim 2 is {img.shape[2]}, need >= {crop_size}"
    assert img.shape[3] >= crop_size, f"Dim 3 is {img.shape[3]}, need >= {crop_size}"
    x = img.shape[1] // 2 - crop_size // 2
    y = img.shape[2] // 2 - crop_size // 2
    z = img.shape[3] // 2 - crop_size // 2
    return img[:, x:x+crop_size, y:y+crop_size, z:z+crop_size]


def preprocess_scan(path):
    """
    Load a NIfTI scan and apply the same preprocessing as the repo's
    ADNI_3D.__getitem__ (datasets/adni_3d.py lines 89-103):
      1. Load voxel data, replace NaN with 0
      2. Normalise to [0, 1] with epsilon for numerical stability
      3. Add channel dim, then center crop to 96x96x96
      4. Return as torch tensor (1, 1, 96, 96, 96)
    """
    img = nib.load(path)
    data = img.get_fdata().squeeze().astype(np.float32)

    # Match repo: replace NaN, normalise to [0,1]
    data[np.isnan(data)] = 0.0
    data = (data - data.min()) / (data.max() - data.min() + 1e-6)

    # Repo adds channel dim first, then crops on axes 1,2,3
    data = np.expand_dims(data, axis=0)  # (1, D, H, W)
    data = center_crop_4d(data, crop_size=96)
    tensor = torch.from_numpy(data).unsqueeze(0)  # (1, 1, 96, 96, 96)
    return tensor


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def build_model_from_repo(repo_dir, weights_path, device, use_age=False):
    """
    Build the model using the repo's own code and load checkpoint weights.

    The checkpoint saved by main.py wraps the model in FullModel(model, loss),
    so state_dict keys are prefixed with 'model.' (from the FullModel wrapper).
    We strip that prefix to match alex_net_complete's own state_dict keys.

    Verified against the actual Google Drive checkpoint (epoch 17, 90.5M params).
    """
    sys.path.insert(0, repo_dir)
    from models.models import NetWork
    from models.classifier import LinearClassifierAlexNet
    from models.LinearModel import alex_net_complete

    # Match the config used for the pretrained checkpoint:
    # expansion=8, feat_dim=1024, nhid=512, n_label=3, Instance norm
    encoder = NetWork(
        in_channel=1,
        feat_dim=1024,
        expansion=8,
        type_name="conv3x3x3",
        norm_type="Instance",
    )
    classifier = LinearClassifierAlexNet(in_dim=1024, n_hid=512, n_label=3)
    model = alex_net_complete(encoder, classifier)

    # Load checkpoint (weights_only=False needed because checkpoint
    # contains optimizer state and other non-tensor data)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"]

    # Strip 'model.' prefix from FullModel wrapper, then 'module.' from
    # DataParallel if present. The Google Drive checkpoint uses 'model.' only.
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k
        if new_key.startswith("module."):
            new_key = new_key[len("module."):]
        if new_key.startswith("model."):
            new_key = new_key[len("model."):]
        cleaned[new_key] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=True)
    if missing:
        print(f"ERROR: missing keys in checkpoint: {missing}")
        sys.exit(1)
    if unexpected:
        print(f"Warning: unexpected keys in checkpoint: {unexpected}")

    model.to(device)
    model.eval()
    print(f"Model loaded on {device}. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(model, scan_files, labels_df, device, use_age):
    """
    Run inference on all scans. Returns a list of result dicts.
    """
    results = []
    total = len(scan_files)
    skipped = 0
    t0 = time.time()

    iterator = enumerate(scan_files)
    if tqdm is not None:
        pbar = tqdm(iterator, total=total, desc="Inference", unit="scan")
    else:
        pbar = iterator

    for idx, path in pbar:
        pid, sid = extract_ids_from_path(path)

        # Look up label and age if labels provided
        label = None
        age_bucket = None
        if labels_df is not None:
            mask = labels_df["participant_id"] == pid
            if sid is not None:
                mask = mask & (labels_df["session_id"] == sid)
            matched = labels_df[mask]
            if len(matched) > 0:
                row = matched.iloc[0]
                label = row.get("diagnosis", None)
                if use_age and "age_rounded" in row:
                    # Repo computes: list(np.arange(0.0,120.0,0.5)).index(age_rounded)
                    # Which equals: int(age_rounded * 2). Max index = 239.
                    age_bucket = int(round(float(row["age_rounded"]) * 2))

        # Preprocess
        try:
            scan_tensor = preprocess_scan(path).to(device)
        except Exception as e:
            if tqdm is not None:
                pbar.write(f"SKIP {os.path.basename(path)}: {e}")
            else:
                print(f"[{idx+1}/{total}] SKIP {os.path.basename(path)}: {e}")
            skipped += 1
            continue

        # Age tensor
        age_tensor = None
        if use_age and age_bucket is not None:
            age_tensor = torch.tensor([age_bucket], dtype=torch.long, device=device)

        # Forward pass
        with torch.no_grad():
            logits = model(scan_tensor, age_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        pred_label = ["CN", "MCI", "AD"][pred_idx]

        results.append({
            "participant_id": pid,
            "session_id": sid,
            "label": label,
            "p_cn": float(probs[0]),
            "p_mci": float(probs[1]),
            "p_ad": float(probs[2]),
            "pred": pred_label,
            "scan_path": path,
        })

        # Update progress bar or print fallback
        if tqdm is not None:
            elapsed = time.time() - t0
            rate = (idx + 1 - skipped) / elapsed if elapsed > 0 else 0
            pbar.set_postfix(pred=pred_label, rate=f"{rate:.1f} scan/s")
        elif (idx + 1) % 10 == 0 or (idx + 1) == total:
            elapsed = time.time() - t0
            rate = (idx + 1 - skipped) / elapsed if elapsed > 0 else 0
            eta = (total - idx - 1) / rate if rate > 0 else 0
            print(f"[{idx+1}/{total}] {pid} -> {pred_label}  "
                  f"({rate:.1f} scan/s, ETA {int(eta//60)}m{int(eta%60):02d}s)")

    elapsed = time.time() - t0
    print(f"\nDone: {len(results)} processed, {skipped} skipped in {elapsed:.0f}s")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run AD classification inference")
    parser.add_argument("--repo_dir", required=True, help="Path to cloned CNN_design_for_AD repo")
    parser.add_argument("--weights", required=True, help="Path to pretrained checkpoint (.pth.tar)")
    parser.add_argument("--scan_dir", required=True, help="Directory with preprocessed NIfTI scans")
    parser.add_argument("--labels", default=None, help="Optional TSV with participant_id, session_id, diagnosis, age_rounded")
    parser.add_argument("--output", default="inference_results.csv", help="Output CSV path")
    parser.add_argument("--use_age", action="store_true", help="Enable age encoding (use for the Google Drive checkpoint)")
    parser.add_argument("--device", default=None, help="Force device (cpu/cuda/cuda:0). Auto-detected if omitted.")
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Scan files
    scan_files = find_nifti_files(args.scan_dir)
    if not scan_files:
        print(f"No NIfTI files found under {args.scan_dir}")
        sys.exit(1)
    print(f"Found {len(scan_files)} scans.")

    # Labels (optional)
    labels_df = None
    if args.labels:
        labels_df = pd.read_csv(args.labels, sep="\t")
        print(f"Loaded {len(labels_df)} label rows.")

    # Build model
    model = build_model_from_repo(args.repo_dir, args.weights, device, args.use_age)

    # Run
    results = run_inference(model, scan_files, labels_df, device, args.use_age)

    # Save
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nResults saved to {args.output}")
    print(f"Total scans processed: {len(df)}")

    # Quick accuracy if labels are present
    labelled = df[df["label"].notna()]
    if len(labelled) > 0:
        acc = (labelled["label"] == labelled["pred"]).mean()
        print(f"Labelled scans: {len(labelled)}, Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()