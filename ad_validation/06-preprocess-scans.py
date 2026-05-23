"""
06-preprocess-scans.py -- Preprocess raw ADNI T1w MRI scans for AD model inference.

Pipeline per scan:
  1. DICOM-to-NIfTI conversion (dcm2niix)
  2. N4 bias field correction
  3. Affine + deformable (SyNRA) registration to MNI152
  4. Save to Clinica-compatible directory structure

Tested: 002_S_0413 session 2006-11-15 -> CN prediction (correct), 37s total.

Usage:
    python 06-preprocess-scans.py \
        --input_dir  ./ad_validation/scans \
        --output_dir ./ad_validation/scans_processed \
        --labels     ./ad_validation/CNN_design_for_AD/datasets/files/Test_diagnosis_ADNI.tsv \
        --workers 2

    The --labels file is used to match DICOM scan dates to the correct
    session IDs (ses-M00, ses-M06, etc.) from the study's test split.
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import time
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ---------------------------------------------------------------------------
# ADNI directory structure parsing
# ---------------------------------------------------------------------------

def discover_dicom_series(input_dir):
    """
    Discover DICOM series from ADNI download structure.
    Expected: input_dir/{subject_id}/MPRAGE/{date}/{image_id}/*.dcm

    Returns list of dicts with keys:
      subject_id, scan_date, image_id, dicom_dir, adni_id
    """
    series = []
    for subject_dir in sorted(Path(input_dir).iterdir()):
        if not subject_dir.is_dir():
            continue
        subject_id = subject_dir.name  # e.g. "002_S_0413"

        # Walk into MPRAGE (or other sequence) subdirectories
        for root, dirs, files in os.walk(subject_dir):
            dcm_files = [f for f in files if f.endswith(".dcm")]
            if not dcm_files:
                # Check for extensionless DICOM
                for f in files[:2]:
                    fpath = os.path.join(root, f)
                    try:
                        with open(fpath, "rb") as fh:
                            fh.seek(128)
                            if fh.read(4) == b"DICM":
                                dcm_files = files
                                break
                    except:
                        pass
            if not dcm_files:
                continue

            # Parse date and image ID from path
            rel = Path(root).relative_to(subject_dir)
            parts = rel.parts  # e.g. ("MPRAGE", "2006-11-15_14_23_26.0", "I30119")

            scan_date = None
            image_id = None
            for p in parts:
                date_match = re.match(r"(\d{4}-\d{2}-\d{2})", p)
                if date_match:
                    scan_date = date_match.group(1)
                if re.match(r"I\d+", p):
                    image_id = p

            # Convert subject ID: 002_S_0413 -> sub-ADNI002S0413
            adni_id = "sub-ADNI" + subject_id.replace("_S_", "S").replace("_", "")

            series.append({
                "subject_id": subject_id,
                "adni_id": adni_id,
                "scan_date": scan_date,
                "image_id": image_id or Path(root).name,
                "dicom_dir": str(root),
            })

    return series


def match_sessions_to_labels(series_list, labels_path):
    """
    Match DICOM scan dates to session IDs from the labels TSV.

    The labels TSV has columns: participant_id, session_id, diagnosis,
    ..., examination_date, ...

    We match by participant_id + closest examination_date.
    """
    if not labels_path or not os.path.exists(labels_path):
        # No labels -- assign sequential session IDs
        for s in series_list:
            s["session_id"] = f"ses-{s['scan_date']}" if s["scan_date"] else "ses-unknown"
            s["matched_label"] = None
        return series_list

    labels = pd.read_csv(labels_path, sep="\t")

    # Build lookup: participant_id -> list of (examination_date, session_id, row)
    label_lookup = defaultdict(list)
    for _, row in labels.iterrows():
        pid = row["participant_id"]
        exam_date = str(row.get("examination_date", ""))
        sid = row["session_id"]
        label_lookup[pid].append((exam_date, sid, row))

    matched = 0
    unmatched = 0

    for s in series_list:
        adni_id = s["adni_id"]
        scan_date = s["scan_date"]
        entries = label_lookup.get(adni_id, [])

        if not entries:
            s["session_id"] = f"ses-{scan_date}" if scan_date else "ses-unknown"
            s["matched_label"] = None
            unmatched += 1
            continue

        # Find closest exam date
        best_match = None
        best_delta = timedelta(days=9999)

        if scan_date:
            scan_dt = datetime.strptime(scan_date, "%Y-%m-%d")
            for exam_date, sid, row in entries:
                try:
                    exam_dt = datetime.strptime(exam_date, "%Y-%m-%d")
                    delta = abs(scan_dt - exam_dt)
                    if delta < best_delta:
                        best_delta = delta
                        best_match = (sid, row)
                except:
                    continue

        if best_match and best_delta <= timedelta(days=60):
            s["session_id"] = best_match[0]
            s["matched_label"] = best_match[1]
            matched += 1
        else:
            # No close date match -- use first entry's session pattern
            s["session_id"] = f"ses-{scan_date}" if scan_date else "ses-unknown"
            s["matched_label"] = None
            unmatched += 1

    print(f"  Session matching: {matched} matched, {unmatched} unmatched")
    return series_list


# ---------------------------------------------------------------------------
# Preprocessing (single scan)
# ---------------------------------------------------------------------------

def preprocess_one(args_tuple):
    """
    Process one DICOM series: convert -> N4 -> register to MNI.
    Designed for ProcessPoolExecutor.

    Returns (dicom_dir, output_path, status, message).
    """
    dicom_dir, output_path, tmp_base = args_tuple

    import ants

    if os.path.exists(output_path):
        return (dicom_dir, output_path, "skipped", "Already exists")

    t0 = time.time()

    try:
        # Step 1: DICOM -> NIfTI
        tmp_nifti = tempfile.mkdtemp(dir=tmp_base)
        cmd = ["dcm2niix", "-z", "y", "-f", "scan", "-o", tmp_nifti, dicom_dir]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        nifti_files = glob.glob(os.path.join(tmp_nifti, "*.nii.gz")) + \
                      glob.glob(os.path.join(tmp_nifti, "*.nii"))
        if not nifti_files:
            return (dicom_dir, "", "error", "dcm2niix produced no output")

        # Pick the largest file (main volume, not a localizer)
        nifti_path = max(nifti_files, key=os.path.getsize)
        t1 = time.time()

        # Step 2: Load and check dimensions
        img = ants.image_read(nifti_path)
        if img.dimension == 4:
            img = ants.from_numpy(
                img.numpy()[:, :, :, 0],
                origin=img.origin[:3],
                spacing=img.spacing[:3],
                direction=img.direction[:3, :3],
            )

        if min(img.shape) < 64:
            return (dicom_dir, "", "error", f"Volume too small: {img.shape}")

        # Step 3: N4 bias field correction
        img_n4 = ants.n4_bias_field_correction(img, shrink_factor=4)
        t2 = time.time()

        # Step 4: MNI registration (rigid + affine + deformable)
        mni = ants.image_read(ants.get_ants_data("mni"))
        reg = ants.registration(
            fixed=mni,
            moving=img_n4,
            type_of_transform="SyNRA",
            reg_iterations=(40, 20, 0),
            verbose=False,
        )
        warped = reg["warpedmovout"]
        t3 = time.time()

        # Step 5: Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        ants.image_write(warped, output_path)

        msg = (f"dcm={t1-t0:.0f}s n4={t2-t1:.0f}s reg={t3-t2:.0f}s "
               f"total={t3-t0:.0f}s shape={warped.shape}")
        return (dicom_dir, output_path, "ok", msg)

    except Exception as e:
        return (dicom_dir, "", "error", str(e))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess ADNI DICOM scans for AD model inference"
    )
    parser.add_argument("--input_dir", required=True,
                        help="Directory with ADNI downloads ({subject_id}/MPRAGE/...)")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for preprocessed NIfTI scans")
    parser.add_argument("--labels", default=None,
                        help="Labels TSV for session matching (e.g. Test_diagnosis_ADNI.tsv)")
    parser.add_argument("--workers", type=int, default=2,
                        help="Parallel workers (default 2; keep low for 16GB RAM)")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("AD Validation — Scan Preprocessing")
    print("=" * 60)

    # Step 1: Discover scans
    print("\n[1/3] Discovering DICOM series...")
    series = discover_dicom_series(input_dir)
    print(f"  Found {len(series)} DICOM series across "
          f"{len(set(s['subject_id'] for s in series))} subjects")

    if not series:
        print("ERROR: No DICOM series found.")
        sys.exit(1)

    # Step 2: Match to labels for session IDs
    print("\n[2/3] Matching scan dates to sessions...")
    series = match_sessions_to_labels(series, args.labels)

    # Build task list with output paths
    tmp_base = tempfile.mkdtemp(prefix="adni_preprocess_")
    tasks = []
    already_done = 0

    for s in series:
        pid = s["adni_id"]
        sid = s["session_id"]
        out_subdir = os.path.join(
            output_dir, pid, sid,
            "t1", "spm", "segmentation", "normalized_space"
        )
        out_path = os.path.join(out_subdir, f"{pid}_{sid}_T1w.nii.gz")

        if os.path.exists(out_path):
            already_done += 1
        else:
            tasks.append((s["dicom_dir"], out_path, tmp_base))

    print(f"\n  Total series:     {len(series)}")
    print(f"  Already done:     {already_done}")
    print(f"  To process:       {len(tasks)}")

    if not tasks:
        print("\nAll scans already processed!")
        return

    # Time estimate
    per_scan = 37  # seconds, from test run
    effective = per_scan / max(args.workers, 1)
    total_est = len(tasks) * effective
    print(f"\n[3/3] Preprocessing (~{per_scan}s/scan, {args.workers} workers)")
    print(f"  Estimated time: {int(total_est//3600)}h {int((total_est%3600)//60)}m")
    print()

    # Process
    ok_count = 0
    err_count = 0
    t_start = time.time()

    if tqdm:
        pbar = tqdm(total=len(tasks), desc="Preprocessing", unit="scan",
                    dynamic_ncols=True)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(preprocess_one, t): t for t in tasks}

        for future in as_completed(futures):
            dicom_dir, out_path, status, message = future.result()
            name = Path(dicom_dir).parts[-3] + "/" + Path(dicom_dir).parts[-1]  # subject/image_id

            if status == "ok":
                ok_count += 1
            elif status == "skipped":
                ok_count += 1
            else:
                err_count += 1

            done = ok_count + err_count
            elapsed = time.time() - t_start
            rate = done / elapsed if elapsed > 0 else 0
            remaining = len(tasks) - done
            eta = remaining / rate if rate > 0 else 0

            if tqdm:
                pbar.update(1)
                pbar.set_postfix(
                    ok=ok_count, err=err_count,
                    rate=f"{rate:.2f}/s",
                    eta=f"{int(eta//60)}m{int(eta%60):02d}s"
                )
                if status == "error":
                    pbar.write(f"  ERROR {name}: {message}")
            else:
                if done % 10 == 0 or done == len(tasks) or status == "error":
                    sym = "OK" if status in ("ok", "skipped") else "ERR"
                    print(f"  [{done}/{len(tasks)}] {sym} {name} -- {message} "
                          f"| {rate:.2f}/s ETA {int(eta//60)}m{int(eta%60):02d}s")

    if tqdm:
        pbar.close()

    total_time = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"Preprocessing complete.")
    print(f"  Processed: {ok_count}")
    print(f"  Errors:    {err_count}")
    print(f"  Time:      {int(total_time//3600)}h {int((total_time%3600)//60)}m {int(total_time%60)}s")
    print(f"  Output:    {output_dir}")
    print(f"\nNext steps:")
    print(f"  python 02-verify.py --scan_dir {output_dir}")
    print(f"  python 03-run-inference.py \\")
    print(f"      --repo_dir ./ad_validation/CNN_design_for_AD \\")
    print(f"      --weights  ./ad_validation/CNN_design_for_AD/saved_model/best_model.pth.tar \\")
    print(f"      --scan_dir {output_dir} \\")
    print(f"      --labels   ./ad_validation/CNN_design_for_AD/datasets/files/Test_diagnosis_ADNI.tsv \\")
    print(f"      --output   ./ad_validation/results/inference_results.csv \\")
    print(f"      --use_age")


if __name__ == "__main__":
    main()
