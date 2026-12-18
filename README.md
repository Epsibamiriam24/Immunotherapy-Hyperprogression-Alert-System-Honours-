# Immunotherapy Hyperprogression Alert System

This project implements an uncertainty-aware 2.5D medical imaging pipeline for early warning of immunotherapy hyperprogression in high-grade gliomas.

## Project objective

The system uses multi-parametric MRI (FLAIR, T1-CE, T2) and an Attention U-Net to segment tumor regions, estimate model uncertainty using Monte Carlo dropout, and provide clinically interpretable heatmaps via Grad-CAM.

## Core workflow

1. Load BraTS MRI volumes.
2. Preprocess the scans into a 9-channel 2.5D representation.
3. Train an Attention U-Net for tumor segmentation.
4. Run Monte Carlo dropout to compute uncertainty maps.
5. Generate explainability heatmaps.
6. Present the output in a Streamlit dashboard.
7. Evaluate using segmentation, uncertainty, and clinical metrics.

## Folder structure

- `data/raw/` - raw BraTS dataset files
- `data/processed/` - preprocessed patient arrays and labels
- `src/` - training, modeling, uncertainty, and evaluation code
- `configs/` - configuration settings
- `notebooks/` - experiments and exploratory analysis
- `app.py` - dashboard entry point

## Dataset placement

After downloading the BraTS dataset, place the raw patient directories under:

`data/raw/`

Example:

`data/raw/BraTS2021/` or `data/raw/BRATS/`

The preprocessing pipeline will load patient volumes from this location.

## Running the Project

### 1. Prerequisites

- Python 3.10 or later
- Windows PowerShell
- A virtual environment tool such as `venv`
- A downloaded BraTS dataset, if preprocessing or retraining is required

### 2. Create and activate a virtual environment

Open PowerShell in the project directory and run:

```powershell
cd D:\Immunotherapy_Hyperprogression_Alert_System

py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If script execution is disabled, enable it for the current user and activate the environment:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Upgrade `pip`, then install the required Python packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Place the dataset

For the preprocessing script currently provided, place the raw BraTS training data at:

```text
data/raw/BraTS2021_Training_Data/BraTS2021_Training_Data/
```

The repository may already contain `.npy` files in `data/processed/`, so preprocessing is only required when those files need to be recreated.

### 5. Preprocess the dataset

Run:

```powershell
python process_dataset.py
```

This creates processed image and mask arrays in `data/processed/`.

### 6. Train the Attention U-Net

Run:

```powershell
python train.py
```

The trained model is saved to:

```text
checkpoints/attention_unet.pt
```

Training uses the processed arrays in `data/processed/`. The process uses a GPU automatically when CUDA is available and otherwise falls back to CPU.

### 7. Run model evaluation

For segmentation and uncertainty evaluation:

```powershell
python evaluate_uncertainty.py
```

The evaluation report is saved to:

```text
results/uncertainty_evaluation.csv
```

To enable optional longitudinal or AUROC analysis, supply the appropriate paths:

```powershell
python evaluate_uncertainty.py --baseline-dir data/processed --clinical-cohort data/clinical_cohort_template.csv
```

`--baseline-dir` should contain baseline arrays named consistently with the post-treatment arrays. The clinical cohort must include `patient` and `label` columns and contain both classes (`0` and `1`) for AUROC calculation.

### 8. Start the Streamlit dashboard

After installing dependencies and ensuring that `checkpoints/attention_unet.pt` exists, run:

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

Use the dashboard sidebar to:

- Upload a post-treatment `.npy` array with shape `(9, 240, 240)`.
- Optionally upload a matching baseline `.npy` array.
- Enter the voxel volume in mm³.

The processed `.npy` files in `data/processed/` may be used as test inputs.

### 9. Stop the application

Press `Ctrl+C` in the PowerShell terminal running Streamlit.

To deactivate the virtual environment:

```powershell
deactivate
```
