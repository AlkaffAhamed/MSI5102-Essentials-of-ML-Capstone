# NEXT-STEPS.md — Handoff for Continuing AD Validation

## Context

We are independently validating the pretrained 3D CNN model from **Razavian et al. (2022)** "CNN Design for Alzheimer's Disease Classification" (Scientific Reports, NYU). The repo is at https://github.com/NYUMedML/CNN_design_for_AD.

The previous Claude session completed the full pipeline from raw ADNI DICOMs through inference and AUC computation. **The model runs and produces predictions, but AUC numbers are 10–28pp below the paper** due to a preprocessing mismatch. The critical next step is re-preprocessing with Clinica/SPM to match the paper's pipeline.

---

## Current State of the Project

### Working directory

All work is in the project root directory (on native WSL2 filesystem for performance).
A copy may also exist on the Windows side (slower I/O via /mnt/c/).

### What exists and works

| File | Status | Notes |
|------|--------|-------|
| `01-setup.sh` | Done | Repo cloned, deps installed, weights downloaded |
| `02-verify.py` | Done | Note: filename is `02-verify.py` not `02-verify-scans.py` as in code-handoff.md |
| `03-run-inference.py` | Done, **patched** | Fixed `extract_ids_from_path` to use first sub-/ses- match, not last (line 73-76: added `and participant_id is None` / `and session_id is None` guards) |
| `04-compute-auc.py` | Done | Works correctly |
| `05-filter-train-subjects.py` | Not needed | We're using the repo's own test split, not custom labels |
| `06-preprocess-scans.py` | Done | DICOM→NIfTI + ANTsPy SyNRA registration. This is the script to REPLACE with Clinica |
| `PRESENTATION.md` | Done | 13-slide deck for handoff to slide-generation agent |
| `adni-download-instructions.md` | Done | Instructions for downloading ADNI scans |
| `adni-subject-list.csv` | Done | 96 ADNI subject IDs in XXX_S_XXXX format |

### Data on disk

```
ad_validation/
├── CNN_design_for_AD/          # Cloned repo (intact, do not modify)
│   ├── saved_model/best_model.pth.tar   # 363 MB pretrained checkpoint
│   └── datasets/files/         # Label TSVs for train/val/test splits
├── scans/                      # Raw ADNI DICOMs (49 subjects, 254 series)
│   └── {XXX_S_XXXX}/MPRAGE/{date}/{image_id}/*.dcm
├── scans_processed/            # ANTsPy-preprocessed NIfTI (211 files) ← TO BE REPLACED
│   └── {sub-ADNI...}/{ses-...}/t1/spm/segmentation/normalized_space/*.nii.gz
├── _test_one/                  # Single-scan test run (can delete)
└── results/
    ├── inference_results.csv       # With --use_age (162 labelled)
    └── inference_no_age.csv        # Without --use_age (162 labelled)
```

### Python environment

Packages installed system-wide with `--break-system-packages` (no venv — `python3.12-venv` not available without sudo):
- torch 2.11.0, torchvision 0.26.0 (CUDA 13.1)
- antspyx 0.6.3, nibabel 5.4.2, pandas 3.0.2, scikit-learn 1.8.0
- gdown 5.2.1, tqdm 4.67.3, dcm2niix 1.0.20250506

**Note:** antspyx downgraded numpy to 2.3.5 and scipy to 1.15.3. If you install Clinica, watch for version conflicts.

### Hardware

- GPU: NVIDIA RTX 5070 Ti (16 GB VRAM) — visible in WSL, PyTorch CUDA confirmed working
- RAM: 16 GB
- Disk: ~238 GB free on C:\
- OS: WSL2 (Ubuntu), kernel 6.6.87.2-microsoft-standard-WSL2

---

## Results So Far

### With ANTsPy preprocessing (current)

| Metric | With Age | Without Age | Paper (NACC) |
|--------|----------|-------------|--------------|
| CN vs rest AUC | 0.6578 | 0.6517 | 0.8512 |
| MCI vs rest AUC | 0.5288 | **0.5989** | 0.6245 |
| AD vs rest AUC | 0.6109 | 0.5981 | 0.8921 |
| Accuracy | 0.2963 | 0.4198 | — |
| Balanced accuracy | 0.4368 | 0.4661 | — |

### Key observations

1. **MCI AUC without age is only 2.6pp from the paper** (0.599 vs 0.625). The model's MCI discrimination partially generalizes even with different preprocessing.
2. **Without age encoding, accuracy is better** (42% vs 30%). The model handles `age_id=None` by skipping the age encoder layer (models/models.py line 134). With our preprocessing, the age signal seems to hurt more than help — possibly because spatial misalignment makes the age correction less meaningful.
3. **Strong CN prediction bias** — model predicts CN for 72% of scans. CN recall is 96% but MCI recall is 17% and AD recall is 18%.
4. **Predictions are directionally correct** — mean P(AD) is highest for true AD (0.213), mean P(CN) is highest for true CN (0.726). The ranking is right, the magnitudes are compressed.

### Why AUCs are low

**Primary cause: preprocessing mismatch.** The model was trained on Clinica t1-volume output (SPM segmentation + DARTEL normalization to MNI). We used ANTsPy SyNRA (rigid + affine + SyN deformable). These produce different spatial normalizations. Since the model center-crops to 96x96x96, even small registration differences change the input substantially.

**Secondary cause: different evaluation cohort.** Paper reports NACC external validation AUCs. We ran on ADNI test split. Different populations, different class distributions (NACC: 63% CN, 16% MCI, 22% AD; our ADNI subset: 15% CN, 43% MCI, 42% AD).

**Tertiary cause: partial test set.** 49 of 96 subjects, 162 of 380 sessions. Higher AUC variance from smaller sample.

---

## What Needs To Be Done

### Task 1: Re-preprocess with Clinica (CRITICAL)

This is the single change that should bring AUCs close to the paper.

#### Option A: Clinica on local machine (free, slow)

1. Install SPM12 standalone (free, no MATLAB license):
   - Download from https://www.fil.ion.ucl.ac.uk/spm/software/spm12/
   - Also download MATLAB Runtime R2019b (free, ~3 GB)
   - Set `$SPM_HOME` to the SPM12 standalone path
   - Set `$MATLABCMD` if needed

2. Install Clinica:
   ```bash
   pip install --break-system-packages clinica
   ```

3. Convert DICOMs to BIDS format first (Clinica requires BIDS):
   ```bash
   clinica convert adni-to-bids /path/to/ADNI_data /path/to/BIDS_output
   ```
   OR use dcm2bids / heudiconv for conversion.

4. Run Clinica t1-volume:
   ```bash
   clinica run t1-volume /path/to/BIDS_output /path/to/CAPS_output
   ```
   The test split used `t1-volume-existing-template` (see `datasets/files/run_adni_preprocess_test.sh` in the repo).

5. Output goes to:
   ```
   CAPS_output/subjects/{sub-XXX}/{ses-XXX}/t1/spm/segmentation/normalized_space/
   ```
   This is already the directory structure our inference script expects.

**Time estimate**: ~15 min/scan × 254 scans = ~63 hours single-threaded. With `-np 4`: ~16 hours. The user's machine has 16 GB RAM, so 2-3 parallel workers max.

#### Option B: AWS (faster, ~$7-10)

Best instance: **c5.9xlarge** (36 vCPUs, 72 GB RAM, $1.53/hr on-demand).

1. Launch Ubuntu 22.04 AMI
2. Install SPM12 standalone + MATLAB Runtime + Clinica + dcm2niix
3. Upload raw DICOMs from `ad_validation/scans/` (~8 GB)
4. Run Clinica with `-np 18` (18 workers, ~4 GB RAM each)
5. Download preprocessed NIfTI files
6. **Estimated time**: ~3.5 hours compute + 1-2 hours setup
7. **Estimated cost**: ~$7-10 on-demand, ~$3-4 spot

#### Option C: Use spot instances for maximum savings

Same as Option B but with spot pricing. c5.9xlarge spot is typically ~$0.50/hr = ~$2-3 total. Risk: instance can be reclaimed, but Clinica can resume from where it left off.

### Task 2: Re-run inference after Clinica preprocessing

Once Clinica output is in place:

```bash
# Point to Clinica output instead of scans_processed
python 03-run-inference.py \
    --repo_dir ./ad_validation/CNN_design_for_AD \
    --weights  ./ad_validation/CNN_design_for_AD/saved_model/best_model.pth.tar \
    --scan_dir ./ad_validation/scans_clinica \
    --labels   ./ad_validation/CNN_design_for_AD/datasets/files/Test_diagnosis_ADNI.tsv \
    --output   ./ad_validation/results/inference_clinica.csv \
    --use_age

python 04-compute-auc.py --results ./ad_validation/results/inference_clinica.csv
```

Expected: AUCs should be within ~5pp of paper values if preprocessing matches.

### Task 3: Download remaining 47 ADNI subjects (optional)

We have 49 of 96 test subjects. The other 47 were not available in the initial ADNI download (the search returned 254 series instead of the expected ~380). To get them:

1. The full subject list is in `adni-subject-list.csv` (96 IDs in ADNI format)
2. Cross-reference against what's in `ad_validation/scans/` to find the missing 47
3. Re-search ADNI IDA portal — the missing subjects may require different search parameters (e.g., different MPRAGE protocol names, or they may be in a different ADNI phase)

### Task 4: NACC validation (optional, for exact paper replication)

The paper's headline numbers (CN 0.8512, MCI 0.6245, AD 0.8921) are on the **NACC external validation set** (2,045 scans, 1,522 subjects). For exact replication:

1. Apply for NACC data access at https://naccdata.org/
2. The repo has `NACC_volumes.tsv` — **warning: this file is comma-separated despite the .tsv extension** (noted in code-handoff.md)
3. Preprocess with Clinica t1-volume
4. Run inference without `--use_age` filtering (NACC subjects are all external, no train overlap)

---

## Bugs Found and Fixed

### 1. `extract_ids_from_path` in `03-run-inference.py` (FIXED)

**Problem**: The function iterated all path parts and took the LAST match for `sub-` and `ses-` prefixes. With Clinica-style output, the filename `sub-ADNI002S0413_ses-M06_T1w.nii.gz` also starts with `sub-`, overwriting the correct directory-level match.

**Fix**: Added `and participant_id is None` / `and session_id is None` guards (lines 73-76) so the FIRST match wins.

**Location**: `03-run-inference.py` lines 70-77

### 2. `06-preprocess-scans.py` used invalid ANTsPy transform type (FIXED in final version)

**Problem**: Initial version used `type_of_transform='SyNQuick'` which doesn't exist in antspyx 0.6.3.

**Fix**: Changed to `'SyNRA'` (rigid + affine + SyN deformable). Valid options include: `Rigid`, `QuickRigid`, `Affine`, `AffineFast`, `SyN`, `SyNRA`, `SyNOnly`, `Elastic`, `ElasticSyN`.

### 3. Session date matching in `06-preprocess-scans.py` (partially addressed)

**Problem**: Matching ADNI DICOM scan dates to test split session IDs (ses-M00, ses-M06, etc.) used a 60-day window on examination_date. 49 of 254 scans had dates far outside any test split session (they're from later ADNI phases, years after the test split timepoints).

**Result**: 162 of 211 preprocessed scans matched to test split labels. The 49 unmatched are genuinely not part of the test set — they're additional longitudinal scans downloaded because ADNI returns ALL sessions for a subject, not just the ones in the paper's split.

**Not a bug per se**, but worth knowing: if you re-preprocess with Clinica, you'll still have this 162/211 split unless you filter the DICOM input to only include sessions matching the test split dates.

---

## Timing Benchmarks (for planning)

| Step | Per-scan | 254 scans (2 workers) |
|------|----------|----------------------|
| DICOM → NIfTI (dcm2niix) | ~5s | 21 min |
| N4 bias correction (ANTsPy) | ~11s | 47 min |
| MNI registration (ANTsPy SyNRA) | ~25s | 1h 6min |
| **ANTsPy preprocessing total** | **~37s** | **1h 19m** |
| MNI registration (Clinica/SPM) | ~15 min | ~16h (4 workers) |
| Inference (GPU, RTX 5070 Ti) | ~0.2s | **38 sec** |
| Inference (CPU fallback) | ~15-30s | ~1-2 hours |
| Scan verification | instant | < 1 sec |
| AUC computation | instant | < 1 sec |

---

## Model Details (verified, for reference)

- **Architecture**: `alex_net_complete(NetWork(encoder), LinearClassifierAlexNet(classifier))`
- **Encoder config**: `in_channel=1, feat_dim=1024, expansion=8, type_name="conv3x3x3", norm_type="Instance"`
- **Classifier config**: `in_dim=1024, n_hid=512, n_label=3`
- **Parameters**: 90,536,771
- **Checkpoint**: Epoch 17, best val accuracy 61.4%. Keys prefixed with `model.` (stripped by inference script).
- **Age encoding**: `AgeEncoding` class uses positional encoding lookup table (512-dim, max_len=240). Age index = `int(age_rounded * 2)`. When `age_id=None`, encoder is skipped entirely (line 134 of models/models.py: `if age_id is not None`).
- **Input**: Single-channel 3D volume, 96x96x96, normalized to [0,1]. NaN replaced with 0.
- **Output**: 3 logits → softmax → [P(CN), P(MCI), P(AD)]
- **Classes**: Index 0=CN, 1=MCI, 2=AD

---

## File Quick Reference

```
~/Alz/
├── 01-setup.sh                    # Setup script (already run)
├── 02-verify.py                   # Scan format verification
├── 03-run-inference.py            # Inference script (PATCHED — see bugs section)
├── 04-compute-auc.py              # AUC computation + paper comparison
├── 05-filter-train-subjects.py    # Train subject filter (not needed for test split)
├── 06-preprocess-scans.py         # ANTsPy preprocessing (TO BE REPLACED with Clinica)
├── PRESENTATION.md                # Slide deck for presentation agent
├── NEXT-STEPS.md                  # This file
├── code-handoff.md                # Original handoff doc (from prior session)
├── adni-download-instructions.md  # ADNI download guide for browser agent
├── adni-subject-list.csv          # 96 test subject IDs (ADNI format)
└── ad_validation/
    ├── CNN_design_for_AD/         # Cloned repo + pretrained weights
    ├── scans/                     # Raw ADNI DICOMs (49 subjects)
    ├── scans_processed/           # ANTsPy output (211 NIfTI) — to be replaced
    └── results/
        ├── inference_results.csv  # Results with --use_age
        └── inference_no_age.csv   # Results without --use_age
```
