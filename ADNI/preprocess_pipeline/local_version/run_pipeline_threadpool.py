import argparse
import gzip
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm


SPM_STANDALONE_CMD = [
    "spm25.exe",
    "batch",
]


def to_matlab_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\")


def find_nii_gz_files(input_dir: Path) -> list[Path]:
    files = []
    for root, _, filenames in os.walk(input_dir):
        for name in filenames:
            if name.lower().endswith(".nii.gz"):
                files.append(Path(root) / name)
    files.sort()
    return files


def get_base_name(input_file: Path) -> str:
    name = input_file.name
    if name.lower().endswith(".raw.nii.gz"):
        return name[:-11]
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    return input_file.stem


def build_job_file(template_text: str, input_file: Path, worker_output_dir: Path, out_job_path: Path) -> None:
    job_text = template_text.replace("[___INPUT_FILE_NAME___]", to_matlab_path(input_file))
    job_text = job_text.replace("[___OUTPUT_DIR___]", to_matlab_path(worker_output_dir))
    out_job_path.write_text(job_text, encoding="utf-8")


def build_wrapper_file(wrapper_template_text: str, job_file_path: Path, out_wrapper_path: Path) -> None:
    text = wrapper_template_text.replace("[___JOB_FILE___]", to_matlab_path(job_file_path))
    out_wrapper_path.write_text(text, encoding="utf-8")


def run_spm_command(cmd: list[str], log_file: Path, cwd_path: Path) -> int:
    with open(log_file, "w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd_path),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        process.wait()
        return process.returncode


def intensity_normalize(data):
    brain = data[data > 0]
    if brain.size == 0:
        return data

    mean = brain.mean()
    std = brain.std()
    if std == 0:
        return data

    return (data - mean) / std


def postprocess_output(spm_output_gz: Path, final_path: Path, do_resize: bool) -> tuple[int, int, int]:
    img = nib.load(str(spm_output_gz))
    data = img.get_fdata()

    if do_resize:
        # Half Size
        zoom_factors = [
            60 / data.shape[0],
            72 / data.shape[1],
            60 / data.shape[2],
        ]
        data = zoom(data, zoom_factors, order=1)
    else:
        # Paper Default
        zoom_factors = [
            121 / data.shape[0],
            145 / data.shape[1],
            121 / data.shape[2],
        ]
        data = zoom(data, zoom_factors, order=1)

    data = intensity_normalize(data)

    tmp_nifti = final_path.parent / (final_path.stem + ".tmp.nii")
    new_img = nib.Nifti1Image(data, img.affine)
    nib.save(new_img, str(tmp_nifti))

    if final_path.exists():
        final_path.unlink()

    with open(tmp_nifti, "rb") as f_in:
        with gzip.open(final_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    
    validate_final_nifti(final_path, tuple(int(x) for x in data.shape[:3]))

    tmp_nifti.unlink()
    return tuple(int(x) for x in data.shape[:3])


def wait_for_valid_nifti(path: Path, retries: int = 10, sleep_s: float = 0.5):
    last_err = None
    time.sleep(sleep_s)
    
    for _ in range(retries):
        if path.exists() and path.stat().st_size > 0:
            try:
                nib.load(str(path))
                return
            except Exception as e:
                last_err = e
        time.sleep(sleep_s)

    raise RuntimeError(f"Output exists but is not a valid NIfTI yet: {path}. Last error: {last_err}")


def validate_final_nifti(path: Path, expected_shape: tuple[int, int, int] | None = None) -> None:
    img = nib.load(str(path))
    data = img.get_fdata()

    actual_shape = tuple(int(x) for x in data.shape[:3])
    if expected_shape is not None and actual_shape != expected_shape:
        raise RuntimeError(
            f"Final output shape mismatch for {path}. "
            f"Expected {expected_shape}, got {actual_shape}"
        )


def process_one_file(
    input_file: Path,
    output_dir: Path,
    pipeline_text: str,
    wrapper_text: str,
    do_resize: bool,
    overwrite: bool,
) -> dict:
    base = get_base_name(input_file)
    final_output = output_dir / f"{base}.nii.gz"

    if final_output.exists() and not overwrite:
        return {
            "input": str(input_file),
            "output": str(final_output),
            "status": "skipped",
            "shape": None,
            "log_file": None,
            "return_code": None,
            "error": None,
        }

    with tempfile.TemporaryDirectory(prefix=f"spm_{base}_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        worker_output_dir = tmpdir / "spm_output"
        worker_output_dir.mkdir(parents=True, exist_ok=True)

        job_file = tmpdir / "pipeline_job_current.m"
        wrapper_file = tmpdir / "pipeline_wrapper_current.m"
        log_file = output_dir / f"{base}.spm.log"

        build_job_file(pipeline_text, input_file, worker_output_dir, job_file)
        build_wrapper_file(wrapper_text, job_file, wrapper_file)

        cmd = SPM_STANDALONE_CMD + [str(wrapper_file)]
        return_code = run_spm_command(cmd, log_file, tmpdir)

        spm_output = worker_output_dir / "woutput.nii.gz"
        wait_for_valid_nifti(spm_output)
        tqdm.write(f"SPM output size: {spm_output.stat().st_size} bytes")
        if not spm_output.exists():
            raise FileNotFoundError(
                f"Expected SPM output not found: {spm_output}. "
                f"Return code: {return_code}. See log: {log_file}"
            )

        shape = postprocess_output(spm_output, final_output, do_resize=do_resize)

        return {
            "input": str(input_file),
            "output": str(final_output),
            "status": "done" if return_code == 0 else "done_with_spm_warning",
            "shape": shape,
            "log_file": str(log_file),
            "return_code": return_code,
            "error": None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SPM pipeline in parallel on all .nii.gz files under input_dir."
    )
    parser.add_argument("input_dir", help="Directory to recursively scan for .nii.gz files")
    parser.add_argument("output_dir", help="Directory for processed outputs")
    parser.add_argument(
        "pipeline_template",
        help="SPM job template .m file (must contain [___INPUT_FILE_NAME___] and [___OUTPUT_DIR___])",
    )
    parser.add_argument(
        "wrapper_template",
        help="SPM wrapper .m template used to execute the job (must contain [___JOB_FILE___])",
    )
    parser.add_argument(
        "-c",
        default="y",
        choices=["y", "n", "Y", "N"],
        help="Set to 'y' to resize output to 60x72x60 before saving (default: y)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess files even if the final output already exists",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel SPM workers to launch (default: 2)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    pipeline_template = Path(args.pipeline_template).resolve()
    wrapper_template = Path(args.wrapper_template).resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not pipeline_template.exists():
        raise FileNotFoundError(f"Pipeline template not found: {pipeline_template}")
    if not wrapper_template.exists():
        raise FileNotFoundError(f"Wrapper template not found: {wrapper_template}")

    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_text = pipeline_template.read_text(encoding="utf-8")
    wrapper_text = wrapper_template.read_text(encoding="utf-8")
    nii_files = find_nii_gz_files(input_dir)

    if not nii_files:
        print("No .nii.gz files found.")
        return

    print(f"Found {len(nii_files)} .nii.gz files.")
    print(f"Using {args.workers} worker(s). Resize flag = {args.c.lower()}")

    failures = []
    results = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_file = {
            executor.submit(
                process_one_file,
                input_file,
                output_dir,
                pipeline_text,
                wrapper_text,
                args.c.lower() == "y",
                args.overwrite,
            ): input_file
            for input_file in nii_files
        }

        with tqdm(total=len(future_to_file), desc="Processing", unit="file") as pbar:
            for future in as_completed(future_to_file):
                input_file = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)

                    if result["status"] == "skipped":
                        tqdm.write(f"Skipped: {Path(result['output']).name}")
                    else:
                        shape_text = result["shape"] if result["shape"] is not None else "unknown"
                        tqdm.write(
                            f"Done: {Path(result['output']).name} | "
                            f"shape={shape_text} | "
                            f"spm_rc={result['return_code']}"
                        )
                except Exception as e:
                    failures.append((str(input_file), str(e)))
                    tqdm.write(f"FAILED: {input_file}")
                    tqdm.write(str(e))
                finally:
                    pbar.update(1)

    print("\nDone.")
    print(f"Completed: {sum(r['status'] != 'skipped' for r in results)}")
    print(f"Skipped:   {sum(r['status'] == 'skipped' for r in results)}")
    print(f"Failed:    {len(failures)}")

    if failures:
        print("\nFailures:")
        for path, err in failures:
            print(f"- {path}: {err}")


if __name__ == "__main__":
    main()
