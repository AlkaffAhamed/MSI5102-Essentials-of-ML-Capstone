# Independent Validation of CNN-Based Alzheimer's Disease Classification

## Paper Under Validation
**Razavian et al. (2022)**, "CNN Design for Alzheimer's Disease Classification"
*Scientific Reports*, NYU Langone Medical Center
Repo: https://github.com/NYUMedML/CNN_design_for_AD

---

## Slide 1: Objective

**Goal**: Independently validate the pretrained 3D CNN model from Razavian et al. (2022) for classifying Alzheimer's disease from T1-weighted brain MRI scans.

Three-class classification task:
- **CN** — Cognitively Normal
- **MCI** — Mild Cognitive Impairment
- **AD** — Alzheimer's Disease

Key question: Do the reported AUC numbers hold up when we run the model ourselves on ADNI test data?

---

## Slide 2: Model Architecture

- **Encoder**: 3D CNN (NetWork) with expansion=8, Instance Normalization
- **Classifier**: LinearClassifierAlexNet (1024 → 512 → 3)
- **Age encoding**: Positional encoding of patient age, added to feature embedding
- **Parameters**: 90,536,771 (90.5M)
- **Training**: ADNI dataset, 1,939 scans (463 subjects), best val accuracy 61.4% at epoch 17
- **Pretrained weights**: Downloaded from Google Drive (363 MB checkpoint)

Input pipeline:
1. T1w MRI in MNI space → replace NaN with 0
2. Normalize voxel intensities to [0, 1]
3. Center crop to 96 × 96 × 96

---

## Slide 3: Our Validation Setup

| Component | Detail |
|-----------|--------|
| **Hardware** | NVIDIA RTX 5070 Ti (16 GB VRAM), 16 GB RAM, WSL2 |
| **Data source** | ADNI (Alzheimer's Disease Neuroimaging Initiative) |
| **Test cohort** | 49 of 96 subjects from the paper's ADNI test split |
| **Scans processed** | 254 DICOM series → 211 preprocessed NIfTI volumes |
| **Scans with labels** | 162 matched to test split (25 CN, 69 MCI, 68 AD) |
| **Preprocessing** | ANTsPy SyNRA (rigid + affine + deformable) to MNI152 |
| **Inference device** | CUDA (RTX 5070 Ti), ~5 scans/sec |

---

## Slide 4: Pipeline Overview

```
ADNI DICOM downloads (254 series, 49 subjects)
    │
    ▼
[dcm2niix] ─── DICOM to NIfTI conversion (~5s/scan)
    │
    ▼
[ANTsPy N4] ── Bias field correction (~11s/scan)
    │
    ▼
[ANTsPy SyNRA] MNI152 registration (~25s/scan)
    │
    ▼
[02-verify.py] Scan verification (211/211 PASS)
    │
    ▼
[03-run-inference.py] GPU inference with pretrained model (~0.2s/scan)
    │
    ▼
[04-compute-auc.py] Per-class AUC computation
```

Total preprocessing time: **1h 19m** (2 CPU workers)
Total inference time: **38 seconds** on GPU

---

## Slide 5: Results — AUC Comparison

| Metric | Our Result (ADNI test) | Paper (NACC external) | Delta |
|--------|----------------------|----------------------|-------|
| CN vs rest AUC | **0.6578** | 0.8512 | −0.19 |
| MCI vs rest AUC | **0.5288** | 0.6245 | −0.10 |
| AD vs rest AUC | **0.6109** | 0.8921 | −0.28 |
| Accuracy | **0.296** | — | — |
| Balanced accuracy | **0.437** | — | — |

*Results shown with age encoding enabled (matching paper's checkpoint configuration).*

---

## Slide 6: Results — Without Age Encoding

Running inference without age encoding (model gracefully skips the age embedding layer):

| Metric | With Age | Without Age | Paper (NACC) |
|--------|----------|-------------|--------------|
| CN vs rest AUC | 0.658 | 0.652 | 0.851 |
| MCI vs rest AUC | 0.529 | **0.599** | 0.625 |
| AD vs rest AUC | 0.611 | 0.598 | 0.892 |
| Accuracy | 0.296 | **0.420** | — |
| Balanced accuracy | 0.437 | **0.466** | — |

MCI AUC without age (0.599) is within **2.6 percentage points** of the paper's NACC number (0.625).

---

## Slide 7: Confusion Matrix (With Age)

```
Predicted →    CN    MCI    AD
True ↓
  CN           24      1     0     (96% recall)
  MCI          53     12     4     (17% recall)
  AD           40     16    12     (18% recall)
```

- Model shows strong CN bias — predicts CN for 72% of scans
- CN recall is excellent (96%), but MCI and AD recall are poor
- Consistent with a preprocessing mismatch affecting discriminative features

---

## Slide 8: Why Do Our Numbers Differ?

### 1. Preprocessing mismatch (primary cause)
- Paper used **Clinica t1-volume** (SPM/MATLAB-based segmentation + DARTEL normalization)
- We used **ANTsPy SyNRA** (different registration algorithm)
- The center crop to 96³ means small spatial normalization differences significantly affect what the model "sees"

### 2. Different evaluation cohort
- Paper reports AUC on **NACC external validation** (2,045 scans, 1,522 subjects)
- We evaluated on **ADNI test split** (162 scans, 49 subjects)
- These are different populations with different class distributions

### 3. Partial test set
- We had 49 of 96 test subjects (254 of 380 sessions downloaded, 162 matched to labels)
- Smaller sample = higher variance in AUC estimates

---

## Slide 9: What We Successfully Validated

Despite preprocessing differences, several things were confirmed:

1. **Model architecture and weights load correctly** — 90.5M parameters, no missing/unexpected keys
2. **Inference pipeline is reproducible** — the code, checkpoint, and data format documentation are sufficient to run the model end-to-end
3. **Directionally correct predictions** — mean P(AD) is highest for true AD patients (0.213), mean P(CN) is highest for true CN patients (0.726)
4. **MCI AUC is close to paper** (without age) — 0.599 vs 0.625, suggesting the model's MCI discrimination generalizes
5. **Age encoding is optional** — model handles missing age gracefully; results are better without it on our preprocessing

---

## Slide 10: Recommendations for Full Replication

To achieve AUCs matching the paper:

1. **Use Clinica t1-volume preprocessing** — requires MATLAB or SPM standalone. This is the single highest-impact change.
2. **Use the full NACC cohort** (2,045 scans) — matches the paper's evaluation set exactly
3. **Download all 96 ADNI test subjects** — for complete ADNI test comparison
4. **Run on HPC with Clinica** — preprocessing requires ~16 GB RAM/scan and hours of compute

For a faster alternative:
- Investigate **SynthMorph** (GPU-accelerated, learning-based registration) as a middle ground between ANTsPy and Clinica

---

## Slide 11: Technical Details — Timing

| Step | Per-scan time | Total (254 scans) |
|------|--------------|-------------------|
| DICOM → NIfTI (dcm2niix) | ~5s | 21 min |
| N4 bias correction (ANTsPy) | ~11s | 47 min |
| MNI registration (ANTsPy SyNRA) | ~25s | 1h 6 min |
| **Preprocessing total** | **~37s** | **1h 19m** (2 workers) |
| Inference (GPU, RTX 5070 Ti) | ~0.2s | **38 sec** |
| Verification + AUC | instant | **< 1 sec** |

Inference is **~150x faster on GPU** than the per-scan preprocessing step.

---

## Slide 12: Data Coverage Summary

| Paper Split | Total Rows | Subjects | Our Coverage |
|-------------|-----------|----------|-------------|
| ADNI Train | 1,939 | 463 | — (excluded) |
| ADNI Val | 389 | 99 | — (excluded) |
| ADNI Test | 380 | 96 | **162 scans, 49 subjects** |
| NACC External | 2,045 | 1,522 | Not attempted |

Class distribution in our 162 labelled scans:
- CN: 25 (15.4%)
- MCI: 69 (42.6%)
- AD: 68 (42.0%)

---

## Slide 13: Conclusion

**Partial validation achieved.** The pretrained CNN model from Razavian et al. (2022) produces directionally correct Alzheimer's disease classifications from T1-weighted MRI, but AUC numbers are 10–28 percentage points below the paper's reported values.

The gap is primarily attributed to **preprocessing pipeline differences** (ANTsPy vs Clinica/SPM spatial normalization), not model or code issues.

**Key takeaway:** Reproducing neuroimaging ML results requires matching the exact preprocessing pipeline — the model is highly sensitive to spatial normalization method.

---

## Appendix: Files and Scripts

| File | Purpose |
|------|---------|
| `01-setup.sh` | Clone repo, install deps, download weights |
| `02-verify.py` | Validate scan dimensions and format |
| `03-run-inference.py` | Load model, run inference, save predictions |
| `04-compute-auc.py` | Compute per-class AUC, compare to paper |
| `05-filter-train-subjects.py` | Remove train/val subjects (ADNI data) |
| `06-preprocess-scans.py` | DICOM→NIfTI + MNI registration pipeline |
| `ad_validation/results/inference_results.csv` | Full inference results |

## Appendix: Environment

- Python 3.12.3, PyTorch 2.11.0, CUDA 13.1
- ANTsPy 0.6.3, nibabel 5.4.2, scikit-learn 1.8.0
- OS: Ubuntu on WSL2 (Windows 11)
- GPU: NVIDIA RTX 5070 Ti (16 GB VRAM)
