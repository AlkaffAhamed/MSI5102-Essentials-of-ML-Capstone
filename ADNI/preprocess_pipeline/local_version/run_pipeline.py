import argparse
import gzip
import os
import shutil
import subprocess
import tempfile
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


def build_job_file(template_text: str, input_file: Path, output_dir: Path, out_job_path: Path) -> None:
    job_text = template_text.replace("[___INPUT_FILE_NAME___]", to_matlab_path(input_file))
    job_text = job_text.replace("[___OUTPUT_DIR___]", to_matlab_path(output_dir))
    #print(job_text)
    out_job_path.write_text(job_text, encoding="utf-8")


def build_wrapper_file(wrapper_template_text: str, job_file_path: Path, out_wrapper_path: Path) -> None:
    text = wrapper_template_text.replace("[___JOB_FILE___]", to_matlab_path(job_file_path))
    #print(text)
    out_wrapper_path.write_text(text, encoding="utf-8")


def stream_command(cmd: list[str]) -> int:
    tqdm.write("Running command:")
    tqdm.write(" ".join(cmd))

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for line in process.stdout:
        tqdm.write(line.rstrip())

    process.wait()
    return process.returncode


def rename_final_output(output_dir: Path, input_file: Path) -> Path:
    src = output_dir / "woutput.nii.gz"
    print(f"Rename {output_dir} -> {input_file}")
    
    if not src.exists():
        raise FileNotFoundError(f"Expected SPM output not found: {src}")

    if input_file.exists():
        input_file.unlink()

    src.rename(input_file)
    return input_file


def cleanup_constant_intermediates(output_dir: Path) -> None:
    print(f"cleanup {output_dir}")
    for f in [
        output_dir / "output.nii",
        output_dir / "woutput.nii",
        output_dir / "woutput.nii.gz",
    ]:
        if f.exists():
            try:
                f.unlink()
            except OSError:
                pass


def intensity_normalize(data):
    brain = data[data > 0]
    if brain.size == 0:
        return data

    mean = brain.mean()
    std = brain.std()
    if std == 0:
        return data

    return (data - mean) / std


def postprocess_output(final_path: Path, do_resize: bool) -> None:
    img = nib.load(str(final_path))
    data = img.get_fdata()

    tqdm.write(f"Loaded final file: {final_path.name} | shape={data.shape}")

    if do_resize:
        tqdm.write("Resizing to 60x72x60...")
        zoom_factors = [
            60 / data.shape[0],
            72 / data.shape[1],
            60 / data.shape[2],
        ]
        data = zoom(data, zoom_factors, order=1)
        tqdm.write(f"Resized shape={data.shape}")

    tqdm.write("Applying intensity normalization...")
    data = intensity_normalize(data)

    tmp_nifti = final_path.parent / (final_path.stem + ".tmp.nii")
    new_img = nib.Nifti1Image(data, img.affine)
    nib.save(new_img, str(tmp_nifti))

    if final_path.exists():
        final_path.unlink()

    with open(tmp_nifti, "rb") as f_in:
        with gzip.open(final_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    tmp_nifti.unlink()
    tqdm.write(f"Saved final output: {final_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SPM pipeline sequentially on all .nii.gz files in a folder."
    )
    parser.add_argument("input_dir", help="Directory to recursively scan for .nii.gz files")
    parser.add_argument("output_dir", help="Directory for processed outputs")
    parser.add_argument("pipeline_template", help="SPM job template .m file (must contain [___INPUT_FILE_NAME___] and [___OUTPUT_DIR___])")
    parser.add_argument("wrapper_template", help="SPM wrapper .m template used to execute the job (must contain [___JOB_FILE___])")
    #parser.add_argument("-c", default="n", help="Set to 'y' to resize output to 60x72x60")
    #parser.add_argument("--overwrite", action="store_true", help="Reprocess files even if output already exists")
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
    #print(nii_files)

    failures: list[tuple[Path, str]] = []

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)

        for input_file in tqdm(nii_files, desc="Processing", unit="file"):
            base = get_base_name(input_file)
            final_output = output_dir / f"{base}.nii.gz"
            #print(base)
            #tqdm.write(f"tqdm.write: {base}")

            if final_output.exists():
                tqdm.write(f"Skipping existing: {final_output.name}")
                continue

            job_file = tmpdir / "pipeline_job_current.m"
            wrapper_file = tmpdir / "pipeline_wrapper_current.m"
            
            #print(job_file)
            #print(wrapper_file)

            try:
                cleanup_constant_intermediates(output_dir)

                build_job_file(pipeline_text, input_file, output_dir, job_file)
                build_wrapper_file(wrapper_text, job_file, wrapper_file)

                cmd = SPM_STANDALONE_CMD + [str(wrapper_file)]
                return_code = stream_command(cmd)

                #if return_code != 0:
                #    raise RuntimeError(f"SPM command failed with exit code {return_code}")

                renamed = rename_final_output(output_dir , final_output)
                tqdm.write(f"Renamed to: {renamed.name} ({renamed})")

                postprocess_output(renamed, True)

                cleanup_constant_intermediates(output_dir)

            except Exception as e:
                failures.append((input_file, str(e)))
                tqdm.write(f"FAILED: {input_file}")
                tqdm.write(str(e))

    print("\nDone.")

    if failures:
        print(f"{len(failures)} file(s) failed:")
        for path, err in failures:
            print(f"- {path}: {err}")


if __name__ == "__main__":
    main()