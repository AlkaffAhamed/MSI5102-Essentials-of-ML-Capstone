import os
import shutil
import pandas as pd
import re
import argparse


def extract_image_id(filename):
    """
    Extract numeric Image Data ID from filename.
    Example:
        I191545.raw.nii.gz → 191545
        191545.nii.gz → 191545
    """
    #match = re.search(r'(\d+)', filename)
    #return match.group(1) if match else None
    return filename.split(".")[0]


def main():
    parser = argparse.ArgumentParser(description="Restructure MRI dataset into BIDS-like format using CSV mapping.")
    parser.add_argument("input_dir", help="Directory containing input .nii/.nii.gz files")
    parser.add_argument("csv_file", help="CSV file containing mapping (participant_id, session_id, Image Data ID)")
    args = parser.parse_args()

    input_dir = args.input_dir
    csv_path = args.csv_file

    output_dir = input_dir.rstrip("/\\") + "_structured"

    # Load CSV
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Build lookup
    lookup = {}
    for _, row in df.iterrows():
        image_id = str(row["Image Data ID"]).strip()
        participant_id = str(row["participant_id"]).strip()
        session_id = str(row["session_id"]).strip()
        lookup[image_id] = (participant_id, session_id)
    #print(lookup)

    # Walk input directory
    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.endswith((".nii", ".nii.gz")):
                continue

            full_path = os.path.join(root, file)
            image_id = extract_image_id(file)
            
            #print(f"{image_id} - {full_path}")

            if not image_id:
                print(f"[SKIP] No ID found: {file}")
                continue

            if image_id not in lookup:
                print(f"[SKIP] No CSV match for ID {image_id}")
                continue

            participant_id, session_id = lookup[image_id]

            # Create target directory
            target_dir = os.path.join(
                output_dir,
                participant_id,
                session_id,
                "t1",
                "spm",
                "segmentation",
                "normalized_space"
            )
            os.makedirs(target_dir, exist_ok=True)

            # New filename
            new_filename = f"{participant_id}_{session_id}_Space_T1w.nii.gz"
            target_path = os.path.join(target_dir, new_filename)
            
            #print(f" => {new_filename}")

            # Move file
            shutil.move(full_path, target_path)

            print(f"[OK] {file} → {target_path}")


if __name__ == "__main__":
    main()