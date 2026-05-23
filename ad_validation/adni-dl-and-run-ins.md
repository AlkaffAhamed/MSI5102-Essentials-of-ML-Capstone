# ADNI Download Instructions for Computer Use

You are logged into the ADNI website (adni.loni.usc.edu). Download T1-weighted MRI scans for exactly 96 subjects listed below. These are the test split subjects for an Alzheimer's classification study.

## Step-by-step

### 1. Navigate to the Image Search

- Go to https://ida.loni.usc.edu/login.jsp if not already there
- Click **SEARCH** in the top nav bar
- Click **Advanced Image Search** (under ADNI)

### 2. Set search filters

In the search form:

- **Project**: ADNI
- **Image Type / Modality**: MRI
- **Image Description / Type**: Select **T1** (or type "MPRAGE" or "T1-weighted")
- **Subject ID**: You will paste subject IDs here (see list below)

### 3. Search by subject ID

Copy and paste ALL of these 96 subject IDs into the Subject ID field. ADNI uses the format `XXX_S_XXXX` (with underscores), not the Clinica `sub-ADNI` prefix.

```
002_S_0413
002_S_0619
002_S_0685
005_S_0222
005_S_0929
005_S_1341
006_S_0547
006_S_1130
007_S_0068
007_S_0249
011_S_0326
013_S_1161
014_S_0328
018_S_0633
022_S_0044
022_S_0750
023_S_0061
023_S_0078
023_S_1262
023_S_1289
024_S_1393
027_S_0408
027_S_0835
027_S_1081
027_S_1082
029_S_0914
029_S_1038
029_S_1215
029_S_1218
032_S_0677
032_S_0718
033_S_0516
033_S_0567
033_S_0889
033_S_0923
033_S_1116
033_S_1281
036_S_0759
036_S_1001
041_S_0446
041_S_1002
041_S_1260
041_S_1368
051_S_1072
051_S_1296
052_S_1251
062_S_0730
067_S_0029
067_S_0038
067_S_0076
067_S_0077
067_S_1253
073_S_0746
094_S_0489
094_S_0526
094_S_1241
094_S_1293
094_S_1402
098_S_0288
098_S_0884
099_S_0534
099_S_1144
109_S_1343
114_S_0458
114_S_1103
126_S_0405
126_S_1077
126_S_1221
127_S_0622
127_S_0684
127_S_0925
127_S_1140
128_S_0517
128_S_0740
128_S_0770
128_S_0863
128_S_1406
128_S_1408
130_S_0232
131_S_0441
131_S_0497
133_S_0912
136_S_0186
136_S_0196
136_S_0873
137_S_0158
137_S_0686
141_S_0851
141_S_0915
141_S_0982
141_S_1094
141_S_1137
141_S_1152
141_S_1231
141_S_1244
941_S_1363
```

### 4. If the search form only accepts one ID at a time

ADNI's Advanced Search may not accept bulk paste. In that case, use the **Simple Image Search** or the **IDA Search** with a CSV upload:

1. Go to **Download** > **Image Collections**
2. Click **Advanced Search**
3. Look for a **CSV Upload** or **Subject List** upload option
4. Upload the file `adni-subject-list.csv` (create it with one ID per line)

Alternatively, search by subject ID one at a time or in small batches, selecting all T1-weighted images for each subject and adding them to your download collection.

### 5. Select the right images

From the search results, you want:
- **Modality**: MRI
- **Type**: T1-weighted (often labeled "MPRAGE", "MP-RAGE", or "Accelerated Sagittal MPRAGE")
- For each subject, select ALL available T1 sessions (the study uses longitudinal visits: M00, M06, M12, M18, M24, M36)
- You need **380 total scans** across the 96 subjects

### 6. Add to collection and download

1. Select all matching images from search results (checkbox at top to select all)
2. Click **Add to Collection** (or "Add to Cart")
3. Go to **Data Collections** or **Download** page
4. Select your collection
5. Choose download format: **NIFTI** if available, otherwise **DICOM** (you'll need to convert later)
6. Click **Download** or **Create Package**
7. ADNI will prepare a zip file -- this may take minutes. Wait for the download link.

### 7. Save location

Download/extract all files to:
```
./ad_validation/scans/
```

## Expected result

- 380 T1-weighted MRI scans across 96 subjects
- Estimated download size: 6-8 GB (zipped)
- Files will need Clinica t1-volume preprocessing before running inference

## Important notes

- If ADNI only offers DICOM format, download that -- we can convert to NIfTI afterward
- Do NOT download the entire ADNI dataset, only these 96 subjects
- Each subject has multiple sessions (timepoints). Get all T1 sessions per subject.
- The 380 scan count comes from the study's test split -- some subjects have more visits than others



# Paper Validation — Run Instructions

Paper: Razavian et al. (2022), *Scientific Reports*
Repo: https://github.com/NYUMedML/CNN_design_for_AD

These scripts reproduce the inference pipeline and compute AUC against the paper's reported numbers on the NACC external cohort.

---

## Option A: Run Locally (free, CPU-only)

### Requirements
- Python 3.8+
- 8 GB RAM minimum (16 GB recommended)
- ~5 GB disk (repo + weights + scans)

### Steps

```bash
# 1. Setup
chmod +x scripts/01_setup.sh
bash scripts/01_setup.sh ./ad_validation

# 2. Get your scans
#    You need preprocessed T1w MRI scans in NIfTI format (.nii or .nii.gz).
#    These must be Clinica t1-volume output (MNI space, each dim >= 96 voxels).
#
#    For ADNI data: apply for access at https://adni.loni.usc.edu/
#    For NACC data: apply at https://naccdata.org/
#
#    Place scans under:
#      ./ad_validation/scans/{participant_id}/{session_id}/t1/spm/segmentation/normalized_space/
#    Or just dump .nii.gz files flat into ./ad_validation/scans/

# 3. Verify scans
python scripts/02_verify_scans.py --scan_dir ./ad_validation/scans

# 4. (If using ADNI data) Filter out training subjects
python scripts/05_filter_train_subjects.py \
    --repo_dir ./ad_validation/CNN_design_for_AD \
    --your_labels ./your_labels.tsv \
    --output ./your_labels_filtered.tsv

# 5. Run inference
python scripts/03_run_inference.py \
    --repo_dir ./ad_validation/CNN_design_for_AD \
    --weights  ./ad_validation/CNN_design_for_AD/saved_model/best_model.pth.tar \
    --scan_dir ./ad_validation/scans \
    --labels   ./your_labels_filtered.tsv \
    --output   ./ad_validation/results/inference_results.csv \
    --use_age

# 6. Compute AUC
python scripts/04_compute_auc.py --results ./ad_validation/results/inference_results.csv
```

**CPU inference speed:** ~15-30 seconds per scan. For 100 scans, expect 30-50 minutes. For 2,000 scans, expect 8-16 hours.

---

## Option B: Cheapest Cloud GPU (Vast.ai — ~$0.15/hr)

Vast.ai rents individual GPUs from third parties. An RTX 3060 or RTX 3070 instance costs $0.10-0.20/hr and is more than enough for this task. Total cost for 2,000 scans: under $1.

### Steps

1. **Create account** at https://vast.ai and add $5 credit (minimum).

2. **Search for an instance:**
   - Go to https://cloud.vast.ai/create/
   - Filter: GPU RAM >= 8 GB, Disk >= 30 GB, Docker image = `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`
   - Sort by price (cheapest first)
   - Pick any RTX 3060 / 3070 / 3080 instance at ~$0.10-0.20/hr

3. **Connect via SSH:**
   ```bash
   # Vast.ai gives you an SSH command like:
   ssh -p 12345 root@<instance-ip>
   ```

4. **Upload your scans:**
   ```bash
   # From your local machine:
   scp -P 12345 -r ./scans root@<instance-ip>:/workspace/scans
   scp -P 12345 ./your_labels.tsv root@<instance-ip>:/workspace/
   scp -P 12345 -r ./scripts root@<instance-ip>:/workspace/scripts
   ```

5. **Run on the instance:**
   ```bash
   cd /workspace
   bash scripts/01_setup.sh /workspace/ad_validation
   
   # Move your uploaded scans into the work dir
   mv /workspace/scans /workspace/ad_validation/scans
   
   # Verify
   python scripts/02_verify_scans.py --scan_dir /workspace/ad_validation/scans
   
   # Filter (if ADNI data)
   python scripts/05_filter_train_subjects.py \
       --repo_dir /workspace/ad_validation/CNN_design_for_AD \
       --your_labels /workspace/your_labels.tsv \
       --output /workspace/your_labels_filtered.tsv
   
   # Inference (GPU auto-detected)
   python scripts/03_run_inference.py \
       --repo_dir /workspace/ad_validation/CNN_design_for_AD \
       --weights  /workspace/ad_validation/CNN_design_for_AD/saved_model/best_model.pth.tar \
       --scan_dir /workspace/ad_validation/scans \
       --labels   /workspace/your_labels_filtered.tsv \
       --output   /workspace/ad_validation/results/inference_results.csv \
       --use_age
   
   # AUC
   python scripts/04_compute_auc.py --results /workspace/ad_validation/results/inference_results.csv
   ```

6. **Download results:**
   ```bash
   # From local machine:
   scp -P 12345 root@<instance-ip>:/workspace/ad_validation/results/inference_results.csv ./
   ```

7. **Destroy the instance** in Vast.ai dashboard to stop billing.

**GPU inference speed:** ~1-2 seconds per scan. 2,000 scans in under 1 hour. Total cost: ~$0.15-0.30.

---

## Option C: Google Colab (free tier)

Works if you have fewer than ~500 scans. Colab's free T4 GPU is sufficient.

1. Upload the scripts folder and your scans to Google Drive.
2. Open a new Colab notebook, select GPU runtime.
3. Mount Drive and run:

```python
from google.colab import drive
drive.mount('/content/drive')

!cp -r /content/drive/MyDrive/scripts /content/scripts
!bash /content/scripts/01_setup.sh /content/ad_validation
# ... then run 02-04 as above, adjusting paths to /content/
```

Colab has session limits (runtime disconnects after ~90 min idle, 12 hr max). Fine for a few hundred scans. Not reliable for 2,000+.

---

## What the Scripts Do

| Script | Purpose |
|---|---|
| `01_setup.sh` | Clone repo, install deps, download pretrained weights |
| `02_verify_scans.py` | Check each scan is valid NIfTI with dims >= 96 |
| `03_run_inference.py` | Load model, preprocess scans, run forward pass, save probabilities |
| `04_compute_auc.py` | Compute per-class AUC and compare to paper |
| `05_filter_train_subjects.py` | Remove ADNI train/val subjects from your scan list |

---

## Preparing Your Labels TSV

If you want AUC computation, create a tab-separated file with these columns:

```
participant_id	session_id	diagnosis	age_rounded
sub-ADNI002S0295	ses-M00	CN	72.5
sub-ADNI002S0295	ses-M12	CN	73.5
sub-NACC056647	ses-M00	CN	57.0
```

- `participant_id`: must match the folder name or appear in the scan path
- `session_id`: must match the folder name (e.g. ses-M00)
- `diagnosis`: one of CN, MCI, AD
- `age_rounded`: age in years, rounded to nearest 0.5 (needed only with `--use_age`)

If you are using the repo's own test split, the file `datasets/files/Test_diagnosis_ADNI.tsv` already has this format.

---

## Preprocessing (if your scans are raw)

If `02_verify_scans.py` fails because your scans are not in MNI space or have wrong dimensions, you need to preprocess them first using Clinica:

```bash
pip install clinica
# Convert to BIDS format first, then:
clinica run t1-volume <bids_dir> <caps_dir> -tsv <subjects.tsv>
```

This is the most time-consuming step (10-30 min per scan on CPU). The model was trained on Clinica t1-volume output, so using a different preprocessing pipeline will likely give different results.

---

## Repo Data Splits (verified counts)

| Split | File | Rows (scans) | Unique subjects | CN | MCI | AD |
|---|---|---|---|---|---|---|
| ADNI Train | `Train_diagnosis_ADNI.tsv` | 1,939 | 463 | 567 | 840 | 527 |
| ADNI Val | `Val_diagnosis_ADNI.tsv` | 389 | 99 | 126 | 138 | 124 |
| ADNI Test | `Test_diagnosis_ADNI.tsv` | 380 | 96 | 105 | 140 | 135 |
| NACC External | `NACC_volumes.tsv` | 2,045 | 1,522 | 1,281 | 322 | 442 |

Note: `NACC_volumes.tsv` is comma-separated (not tab-separated despite the .tsv extension). The scripts handle both formats.

## Expected Results

On the NACC external validation cohort (1,522 subjects, 2,045 scans), the paper reports:

| Class | AUC |
|---|---|
| CN vs rest | 0.8512 |
| MCI vs rest | 0.6245 |
| AD vs rest | 0.8921 |

If your numbers are within ~5 percentage points of these, the model validates on your data. If significantly lower, the most common causes are preprocessing mismatches or population differences.

## Checkpoint Details (verified)

The Google Drive checkpoint (`best_model.pth.tar`, 346 MB) contains:
- Epoch 17, best validation accuracy 61.4%, best loss 0.744
- 90,536,771 parameters (expansion=8, feat_dim=1024, nhid=512)
- State dict keys prefixed with `model.` (from FullModel wrapper)
- Includes age encoder weights (AgeEncoding with 512-dim positional encoding)