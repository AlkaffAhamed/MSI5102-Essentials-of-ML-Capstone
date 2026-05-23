# MSI5102 Essentials of ML Capstone Project

This repository contains our code files for the Capstone Project of module MSI5102 Essentials of Machine Learning. 

Group: 13

Team Members: A AlkaffAhamed, Dev Akhbar, Liang Kaixin, Fok Yan Ho, Luo Yinli Jennifer, Tan Yi Chun

Submission Date: 9th April 2026

------



**Selected Paper**: Generalizable deep learning model for early Alzheimer’s disease detection from structural MRIs (`Handouts/EEE_Razavan_Alzimer_MRIs.pdf`)
Link: [https://doi.org/10.1038/s41598-022-20674-x](https://doi.org/10.1038/s41598-022-20674-x)
Author's Code: [NYUMedML/CNN_design_for_AD](https://github.com/NYUMedML/CNN_design_for_AD)

- Initially, this project was attempted to run on local
- Due to computing limitations, most programs were executed in Runpod cloud 

## Part 1: ROI Model with all Datasets

The ROI are provided by the author 

1. **Clone** the author's repository, the required data are inside `Data` folder
2. Copy over the `02_Classical_ML_Reproduction.ipynb` file and **run the notebook** it with the author's data

## Part 2: DL Model with ADNI Dataset

- This entire part was attempted in local, then moved to Runpod cloud
- Training and inferences were done using **RTX5090 (32GB)** instances
- Preprocessing was done using **32 vCPU (5GHz)** instances

### Steps: 

1. **Run** the `01_Setup.ipynb` program to generate the list of files to download

2. **Download the ADNI dataset** according to the author's instructions by filtering the subjects and the scan type MP-RAGE (and other spelling variations)

3. **Convert** the downloaded files to NIfTI files

   ```bash
   cd ADNI/preprocess_pipeline/local_version/
   python convert.py <input_dir> <output_dir>
   ```

4. Run the **preprocessing pipeline** (recommended to do this in cloud with 32 vCPU)
   ```bash
   cd ADNI/preprocess_pipeline/
   python run_full_pipeline3.py <NIfTI_dir> <output_dir_paper> <output_dir_rm_skull> tpipe_rmbrain_job_cloud.m tpipe_rmbrain.m --workers <no_of_threads>
   ```

5. **Restructure** into CAPS Directory Structure

   ```bash
   cd ADNI/preprocess_pipeline/caps_restructure.py
   python run_full_pipeline3.py <input_dir> <output_dir>
   ```

6. *From this step onwards, it is recommended to use the GPU instance (RTX5090).* 
   Change directory `cd ADNI/01_Verify/` , then download the model weights provided by the author and put it in the folder `ADNI/01_Verify/saved_model/` 

7. **Run inferences** in `01_Verify` folder by running the notebook `models/01_Model_eval.ipynb`

8. For the directories `02_Reproduce`, `03_Skull_Rm`, `04_resnet18_1`, `05_resnet18_2`, `06_resnet18_4`,
   **train the model** by running `main.py`, then **do the inferences** by running the notebook `models/Model_eval.ipynb`

## Part 3: DL Model with NACC and SCAN Datasets (External Validation)

Follow instructions inside the folder `ad_validation_nacc`

