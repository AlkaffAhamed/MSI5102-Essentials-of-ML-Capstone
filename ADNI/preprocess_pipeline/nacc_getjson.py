import os
import json
import zipfile
import argparse
import csv
from typing import Any, Dict, List


JSON_FIELDS = ["Modality", "MagneticFieldStrength", "ImagingFrequency", "Manufacturer", "ManufacturersModelName", "InstitutionName", "PatientPosition", "ProcedureStepDescription", "SoftwareVersions", "MRAcquisitionType", "SeriesDescription", "ProtocolName", "ScanningSequence", "SequenceVariant", "ScanOptions", "ImageType", "SeriesNumber", "AcquisitionTime", "AcquisitionNumber", "SliceThickness", "SpacingBetweenSlices", "SAR", "EchoTime", "RepetitionTime", "InversionTime", "FlipAngle", "CoilString", "PercentPhaseFOV", "PercentSampling", "AcquisitionMatrixPE", "ReconMatrixPE", "PixelBandwidth", "ImageOrientationPatientDICOM", "InPlanePhaseEncodingDirectionDICOM", "ConversionSoftware", "ConversionSoftwareVersion"]


def flatten_value(value: Any) -> str:
    """
    Convert any JSON value into a 1-line string.
    - Scalars become normal strings
    - Lists/dicts become compact JSON strings
    - None becomes empty string
    """
    if value is None:
        return ""

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    return str(value).replace("\r", " ").replace("\n", " ").strip()


def extract_fields_from_json(json_obj: Dict[str, Any]) -> Dict[str, str]:
    """
    Extract the configured fields from a parsed JSON object.
    Missing fields are returned as empty strings.
    """
    row = {}
    for field in JSON_FIELDS:
        row[field] = flatten_value(json_obj.get(field))
    return row


def process_zip(zip_path: str) -> List[Dict[str, str]]:
    """
    Read a zip file without extracting it.
    Find all .json files inside, parse them, and return rows for CSV output.
    """
    rows: List[Dict[str, str]] = []
    zip_name = os.path.basename(zip_path)
    
    #print(f"process_zip({zip_path})")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            #print("[ZIP OPEN] {zf.infolist()}")
            for member in zf.infolist():
                if member.is_dir():
                    continue

                if not member.filename.lower().endswith(".json"):
                    continue

                try:
                    with zf.open(member, "r") as f:
                        raw = f.read()
                    json_obj = json.loads(raw.decode("utf-8"))

                    row = {
                        "zip_file_name": zip_name,
                        "json_path": member.filename,
                    }
                    row.update(extract_fields_from_json(json_obj))
                    rows.append(row)

                except UnicodeDecodeError:
                    row = {
                        "zip_file_name": zip_name,
                        "json_path": member.filename,
                    }
                    for field in JSON_FIELDS:
                        row[field] = ""
                    row["SeriesDescription"] = "[ERROR: JSON not UTF-8 decodable]"
                    rows.append(row)

                except json.JSONDecodeError:
                    row = {
                        "zip_file_name": zip_name,
                        "json_path": member.filename,
                    }
                    for field in JSON_FIELDS:
                        row[field] = ""
                    row["SeriesDescription"] = "[ERROR: Invalid JSON]"
                    rows.append(row)

    except zipfile.BadZipFile:
        print(f"[ERROR] Bad zip file: {zip_path}")
    except Exception as e:
        print(f"[ERROR] Failed processing {zip_path}: {e}")

    return rows


def find_zip_files(input_dir: str) -> List[str]:
    """
    Recursively find all .zip files under input_dir.
    """
    zip_files = []
    #print(f"find_zip_files({input_dir})")
    for root, _, files in os.walk(input_dir):
        #print(f"files={files}")
        for file_name in files:
            if file_name.lower().strip().endswith(".zip"):
                zip_files.append(os.path.join(root, file_name.strip()))
    zip_files.sort()
    return zip_files


def write_csv(rows: List[Dict[str, str]], output_csv: str) -> None:
    """
    Write all collected rows to CSV.
    """
    columns = ["zip_file_name", "json_path"] + JSON_FIELDS

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Scan all zip files in a directory without extracting them, "
            "find JSON files inside each zip, and export selected JSON fields to CSV."
        )
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing zip files. Search is recursive."
    )
    parser.add_argument(
        "output_csv",
        help="Path to output CSV file."
    )
    args = parser.parse_args()

    zip_files = find_zip_files(args.input_dir)
    print(f"Found {len(zip_files)} zip file(s).")

    all_rows: List[Dict[str, str]] = []

    for idx, zip_path in enumerate(zip_files, start=1):
        print(f"[{idx}/{len(zip_files)}] Processing: {zip_path}")
        rows = process_zip(zip_path)
        all_rows.extend(rows)

    print(f"Collected {len(all_rows)} JSON record(s).")
    write_csv(all_rows, args.output_csv)
    print(f"Done. CSV written to: {args.output_csv}")


if __name__ == "__main__":
    main()

