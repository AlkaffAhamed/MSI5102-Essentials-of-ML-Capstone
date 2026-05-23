import os
import sys
import subprocess
from tqdm import tqdm


def is_dicom_series(folder):
    try:
        files = os.listdir(folder)
        dcm_files = [f for f in files if f.lower().endswith(".dcm")]
        return len(dcm_files) > 20
    except:
        return False


def collect_jobs(input_root):
    jobs = []

    for subject in os.listdir(input_root):
        subject_path = os.path.join(input_root, subject)
        if not os.path.isdir(subject_path):
            continue

        for modality in os.listdir(subject_path):
            modality_path = os.path.join(subject_path, modality)
            if not os.path.isdir(modality_path):
                continue

            for scan_folder in os.listdir(modality_path):
                scan_path = os.path.join(modality_path, scan_folder)
                if not os.path.isdir(scan_path):
                    continue

                for image_id in os.listdir(scan_path):
                    image_path = os.path.join(scan_path, image_id)
                    if not os.path.isdir(image_path):
                        continue

                    if is_dicom_series(image_path):
                        jobs.append((subject, image_id, image_path))

    return jobs


def run_dcm2niix(image_path, output_dir, filename):
    cmd = [
        "dcm2niix",
        "-z", "y",
        "-b", "y",
        "-ba", "y",
        "-o", output_dir,
        "-f", filename,
        image_path
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    for line in process.stdout:
        tqdm.write(line.strip())

    process.wait()


def convert(input_root, output_root):
    jobs = collect_jobs(input_root)

    print(f"Total valid scans found: {len(jobs)}")

    for subject, image_id, image_path in tqdm(jobs, desc="Converting", unit="scan"):
        filename = image_id + ".raw"  # or f"{subject}_{image_id}"

        output_nii = os.path.join(output_root, filename + ".nii.gz")

        if os.path.exists(output_nii):
            continue

        run_dcm2niix(image_path, output_root, filename)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert.py <input_dir> <output_dir>")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2]

    os.makedirs(output_dir, exist_ok=True)

    convert(input_dir, output_dir)