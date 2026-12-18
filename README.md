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
