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
