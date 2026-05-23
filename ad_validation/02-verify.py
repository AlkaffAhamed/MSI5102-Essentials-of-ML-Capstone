"""
02_verify_scans.py — Check scan format before running inference.

Verifies:
  - Files are valid NIfTI
  - Shape and voxel size match what the model expects
  - Prints a summary with pass/fail per scan

Usage:
    python 02_verify_scans.py --scan_dir /path/to/scans
"""

import argparse
import glob
import os
import sys

import nibabel as nib
import numpy as np


def find_nifti_files(scan_dir):
    """Find all .nii and .nii.gz files recursively."""
    patterns = ["**/*.nii", "**/*.nii.gz"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(scan_dir, pat), recursive=True))
    return sorted(set(files))


def check_scan(path, expected_min_dim=96):
    """
    Check a single scan.

    The repo's ADNI_3D dataset crops to 96x96x96 from the Clinica
    t1-volume output. Clinica normalises to MNI space at various
    resolutions. The key requirement is that each spatial dimension
    is >= 96 so the center crop works.

    Returns (ok: bool, info: dict).
    """
    info = {"path": path, "ok": True, "issues": []}
    try:
        img = nib.load(path)
    except Exception as e:
        info["ok"] = False
        info["issues"].append(f"Failed to load: {e}")
        return info

    shape = img.shape
    zooms = img.header.get_zooms()
    info["shape"] = shape
    info["voxel_size"] = zooms

    if len(shape) < 3:
        info["ok"] = False
        info["issues"].append(f"Expected 3D volume, got {len(shape)}D")
        return info

    # Check each spatial dim is at least 96
    for i, dim in enumerate(shape[:3]):
        if dim < expected_min_dim:
            info["ok"] = False
            info["issues"].append(
                f"Dimension {i} is {dim}, needs >= {expected_min_dim}. "
                "Run Clinica t1-volume preprocessing first."
            )

    # Warn if voxel size looks unusual (not in 1.0-2.0 mm range)
    for i, z in enumerate(zooms[:3]):
        if z < 0.5 or z > 3.0:
            info["issues"].append(
                f"Voxel size dim {i} = {z:.3f} mm — outside typical 0.5-3.0 mm range. "
                "Verify preprocessing."
            )

    return info


def main():
    parser = argparse.ArgumentParser(description="Verify MRI scans for AD model inference")
    parser.add_argument("--scan_dir", required=True, help="Directory containing .nii/.nii.gz files")
    args = parser.parse_args()

    files = find_nifti_files(args.scan_dir)
    if not files:
        print(f"No .nii or .nii.gz files found under {args.scan_dir}")
        sys.exit(1)

    print(f"Found {len(files)} NIfTI files.\n")

    ok_count = 0
    fail_count = 0

    for f in files:
        info = check_scan(f)
        status = "OK" if info["ok"] else "FAIL"
        shape_str = str(info.get("shape", "?"))
        voxel_str = str(tuple(round(v, 2) for v in info.get("voxel_size", ())))

        print(f"[{status}] {os.path.basename(f)}")
        print(f"       Shape: {shape_str}  Voxel: {voxel_str}")
        for issue in info["issues"]:
            print(f"       ! {issue}")

        if info["ok"]:
            ok_count += 1
        else:
            fail_count += 1

    print(f"\nSummary: {ok_count} OK, {fail_count} FAIL out of {len(files)} scans.")
    if fail_count > 0:
        print("Fix failed scans before running inference (likely need Clinica t1-volume preprocessing).")
        sys.exit(1)
    else:
        print("All scans pass. Ready for inference.")


if __name__ == "__main__":
    main()