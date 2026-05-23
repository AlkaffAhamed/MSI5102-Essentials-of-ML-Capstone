# AD Paper Validation -- Claude Code Setup & Run

Paper: Razavian et al. (2022), Scientific Reports
Repo: https://github.com/NYUMedML/CNN_design_for_AD

The user has these scripts in the project folder (dash-case filenames):
- `01-setup.sh`
- `02-verify-scans.py`
- `03-run-inference.py`
- `04-compute-auc.py`
- `05-filter-train-subjects.py`

## What to do

### 1. Make the setup script executable and run it

```bash
chmod +x 01-setup.sh
bash 01-setup.sh ./ad_validation
```

This clones the repo, installs deps (torch, nibabel, numpy, pandas, scikit-learn, pyyaml, gdown, tqdm), and downloads the pretrained weights (346 MB) from Google Drive.

### 2. Get scans into place

The user needs preprocessed T1w MRI scans in NIfTI format (.nii or .nii.gz). These must be Clinica t1-volume output (MNI space, each spatial dim >= 96 voxels).

Place scans under:
```
./ad_validation/scans/{participant_id}/{session_id}/t1/spm/segmentation/normalized_space/
```
Or flat: `./ad_validation/scans/*.nii.gz`

For ADNI data: https://adni.loni.usc.edu/
For NACC data: https://naccdata.org/

### 3. Verify scan format

```bash
python 02-verify-scans.py --scan_dir ./ad_validation/scans
```

### 4. Filter training subjects (ADNI data only, skip for NACC)

```bash
python 05-filter-train-subjects.py \
    --repo_dir ./ad_validation/CNN_design_for_AD \
    --your_labels ./your_labels.tsv \
    --output ./your_labels_filtered.tsv
```

### 5. Run inference

```bash
python 03-run-inference.py \
    --repo_dir ./ad_validation/CNN_design_for_AD \
    --weights  ./ad_validation/CNN_design_for_AD/saved_model/best_model.pth.tar \
    --scan_dir ./ad_validation/scans \
    --labels   ./your_labels_filtered.tsv \
    --output   ./ad_validation/results/inference_results.csv \
    --use_age
```

`--use_age` is correct for the Google Drive checkpoint (trained with age encoding).
Without `--labels`, inference still runs but no AUC can be computed.
Has a tqdm progress bar. Falls back to rate + ETA printout if tqdm is missing.

### 6. Compute AUC

```bash
python 04-compute-auc.py --results ./ad_validation/results/inference_results.csv
```

Compares per-class AUC to paper's NACC numbers:
- CN vs rest: 0.8512
- MCI vs rest: 0.6245
- AD vs rest: 0.8921

## Labels TSV format

Tab-separated, columns:
```
participant_id	session_id	diagnosis	age_rounded
sub-ADNI002S0295	ses-M00	CN	72.5
sub-NACC056647	ses-M00	CN	57.0
```

`age_rounded`: age in years rounded to nearest 0.5. Needed only with `--use_age`.
The repo's own test split at `datasets/files/Test_diagnosis_ADNI.tsv` already has this format.

## Verified details about the model

- Architecture: NetWork (3D CNN encoder) + LinearClassifierAlexNet (classifier), wrapped in alex_net_complete
- Config: expansion=8, feat_dim=1024, nhid=512, n_label=3, Instance norm
- Checkpoint keys prefixed with `model.` (from FullModel wrapper in lib/utils.py). Scripts strip this.
- 90,536,771 parameters. Epoch 17. Best val accuracy 61.4%.
- Preprocessing: replace NaN with 0, normalise to [0,1] with epsilon 1e-6, center crop to 96x96x96
- Age encoding: index into np.arange(0.0, 120.0, 0.5), i.e. int(age_rounded * 2)

## Verified data split counts

| Split | Rows | Subjects | CN | MCI | AD |
|---|---|---|---|---|---|
| ADNI Train | 1,939 | 463 | 567 | 840 | 527 |
| ADNI Val | 389 | 99 | 126 | 138 | 124 |
| ADNI Test | 380 | 96 | 105 | 140 | 135 |
| NACC External | 2,045 | 1,522 | 1,281 | 322 | 442 |

NACC_volumes.tsv is comma-separated despite the .tsv extension.

## CPU speed

~15-30 seconds per scan. 100 scans = 30-50 min. 2,000 scans = 8-16 hours.
On GPU (any RTX 3060+): ~1-2 seconds per scan.