#!/usr/bin/env bash
# 01_setup.sh — Clone repo, download weights, install dependencies.
# Run this once before anything else.

set -euo pipefail

WORK_DIR="${1:-$(pwd)/ad_validation}"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== 1. Clone the repo ==="
if [ ! -d "CNN_design_for_AD" ]; then
    git clone https://github.com/NYUMedML/CNN_design_for_AD.git
else
    echo "Repo already cloned, skipping."
fi

echo "=== 2. Install Python dependencies ==="
pip install torch torchvision nibabel numpy pandas scikit-learn pyyaml gdown tqdm

echo "=== 3. Download pretrained weights from Google Drive ==="
WEIGHTS_DIR="$WORK_DIR/CNN_design_for_AD/saved_model"
mkdir -p "$WEIGHTS_DIR"
WEIGHTS_PATH="$WEIGHTS_DIR/best_model.pth.tar"

if [ ! -f "$WEIGHTS_PATH" ]; then
    # Google Drive file ID from the repo README
    gdown "1zU21Kin9kXg_qmj7w_u5dGOjXf1D5fa7" -O "$WEIGHTS_PATH"
else
    echo "Weights already downloaded, skipping."
fi

echo "=== 4. Create output directories ==="
mkdir -p "$WORK_DIR/results"
mkdir -p "$WORK_DIR/scans"

echo ""
echo "Setup complete."
echo "Work directory: $WORK_DIR"
echo "Weights:        $WEIGHTS_PATH"
echo ""
echo "Next steps:"
echo "  1. Place your preprocessed .nii or .nii.gz scans under $WORK_DIR/scans/"
echo "     Expected structure (Clinica t1-volume output):"
echo "       scans/{participant_id}/{session_id}/t1/spm/segmentation/normalized_space/*T1w.nii"
echo "     OR flat layout: scans/*.nii.gz  (script 03 supports both)"
echo "  2. Run: python 02_verify_scans.py --scan_dir $WORK_DIR/scans"
echo "  3. Run: python 03_run_inference.py --help"