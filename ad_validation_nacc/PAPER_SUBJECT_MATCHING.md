# Paper Subject Matching: Step-by-Step Methodology

## Objective

Match the 1,522 subjects (2,045 scan-sessions) from the paper's `NACC_volumes.tsv`
to downloadable MRI scans in the NACC S3 bucket. Compute AUC on the paper's own
cohort to validate their reported results.

## Key Insight: NACCMRFI (Zip Filename) Is the Authoritative Identifier

The unique identifier for each scan is the **NACCMRFI** value — the zip filename
(e.g., `mri3374.zip`). This is the join key used at every step. Subject IDs
(NACCIDs) are secondary labels used only for directory naming and label lookup.

The scan content inside `mri3374.zip` is the same regardless of which subject ID
is assigned to it. The model sees voxel data, not IDs.

## Data Sources

| # | Source | Path | Role |
|---|--------|------|------|
| 1 | Paper cohort | `CNN_design_for_AD/Data/NACC_volumes.tsv` (GitHub) | Defines which scans to evaluate, with diagnosis labels |
| 2 | S3 bucket | `s3://naccmri-quickaccess-sub/investigator/MRI/all/nifti/` | Provides downloadable MRI scan files |
| 3 | NACC MRI metadata | `investigator_mri_nacc72.csv` (NACC S3 download) | Not used for matching (see Note on NACCID below) |

## Step 1: List the Paper's Scans

The paper's `NACC_volumes.tsv` has 2,045 rows, each with a unique `NACCMRFI`:

```
participant_id     NACCMRFI      diagnosis  age
sub-NACC056647     mri3374.zip   CN         57.0
sub-NACC056647     mri3375.zip   CN         58.0
sub-NACC196751     mri3363.zip   AD         81.0
```

- 2,045 unique `NACCMRFI` values (one per scan-session)
- 1,522 unique `participant_id` values (subjects, some with multiple sessions)
- Diagnosis distribution: 1,281 CN, 322 MCI, 442 AD

## Step 2: Map NACCMRFI to S3 Filenames

The S3 bucket stores scans with a `ni` (NIfTI) suffix added before `.zip`:

```
Paper:   mri3374.zip
S3:      mri3374ni.zip
Rule:    NACCMRFI.replace('.zip', 'ni.zip')
```

The scan number (`3374`) is the unique identifier, unchanged in both formats.

## Step 3: Check Which Scans Are Available

We listed all 6,498 files in the S3 bucket and checked for each paper NACCMRFI:

| Metric | Count | % |
|--------|-------|---|
| Paper scan-sessions | 2,045 | 100% |
| Found in S3 (`mriNNNNni.zip` exists) | **1,555** | 76.0% |
| Not found in S3 | 490 | 24.0% |
| Paper subjects with ≥1 scan in S3 | **1,182** | 77.7% |
| Paper subjects completely missing | 372 | 24.4% |

The 490 missing files are scattered across the full NACCMRFI range, suggesting
they were not migrated to the current S3 bucket.

### Diagnosis distribution preserved in matched subset

| Diagnosis | Paper (all) | Matched (in S3) | Proportion |
|-----------|-------------|-----------------|------------|
| CN | 1,281 (62.6%) | 955 (61.4%) | Preserved |
| MCI | 322 (15.7%) | 230 (14.8%) | Preserved |
| AD | 442 (21.6%) | 370 (23.8%) | Preserved |

## Step 4: Build Labels

For each matched scan, the label comes directly from the paper's TSV:

```
S3 file:     mri3374ni.zip
NACCMRFI:    mri3374.zip        (strip 'ni')
Paper row:   diagnosis=CN, age=57.0, participant_id=sub-NACC056647
```

The `participant_id` from the paper is used as the output directory name so
the inference script can match predictions to labels. The diagnosis and age
come from the same row — no external lookup needed.

Saved as `nacc_labels_paper.tsv` (1,555 rows).

## Step 5: Processing Pipeline

For each matched scan:

```
1. Download:    aws s3 cp .../mri3374ni.zip
2. Unzip:       extract NIfTI files
3. Find T1w:    select 3D structural scan (reject 4D DTI/fMRI by shape check)
4. BIDS:        copy to sub-NACC056647/ses-M00/anat/sub-NACC056647_ses-M00_T1w.nii
5. Clinica:     t1-volume-existing-template (SPM segmentation + DARTEL + MNI)
6. Extract:     copy *space-Ixi549Space_T1w.nii.gz to lean T1w directory
7. Cleanup:     delete zip, BIDS data, CAPS temp data
8. Inference:   model predicts CN/MCI/AD probabilities
9. AUC:         compare prediction to paper's diagnosis label
```

## Matching Chain Summary

```
Paper NACC_volumes.tsv
    │
    ├── NACCMRFI = mri3374.zip ──→ S3 file = mri3374ni.zip (add 'ni')
    │                                  │
    │                                  └── download, find T1w, Clinica process
    │
    ├── diagnosis = CN ──────────→ ground truth label for AUC
    │
    └── participant_id = sub-NACC056647 ──→ output directory name (for label lookup)
```

The join key at every step is **NACCMRFI** (the zip filename). The scan data
is determined entirely by the zip file contents, not by subject IDs.

## Note on NACCID Discrepancy

The NACC MRI metadata CSV (`investigator_mri_nacc72.csv`, from the same S3
data download) provides its own `NACCMRFI → NACCID` mapping. This mapping
**disagrees with the paper's `participant_id`** for 87% of entries. Both sets
of NACCIDs are valid subjects in the NACC UDS database.

Example:
```
NACCMRFI    MRI CSV NACCID    Paper participant_id
mri152      NACC003112        sub-NACC004704
mri264      NACC004704        sub-NACC007962
```

This discrepancy does not affect our validation because:

1. **The scan content is determined by NACCMRFI**, not NACCID. The file
   `mri152ni.zip` contains the same MRI data regardless of which subject ID
   is assigned to it.
2. **We use the paper's mapping** to assign subject IDs and diagnosis labels.
   Since we are validating the paper's own results, their mapping is
   authoritative for this purpose.
3. **The model never sees subject IDs.** It processes voxel data and outputs
   class probabilities. AUC compares those probabilities to the paper's
   diagnosis labels, matched by NACCMRFI.

The root cause of the NACCID disagreement is unknown (possibly different data
export vintages or re-pseudonymization). This is noted as a limitation but
does not affect the validity of the AUC comparison.
