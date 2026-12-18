from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import SimpleITK as sitk

def load_nifti_volume(path: str) -> np.ndarray:
    """Load a medical image volume from a NIfTI file."""
    import nibabel as nib

    image = nib.load(path)
    data = image.get_fdata(dtype=np.float32)
    return np.asarray(data)


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Normalize intensity values to a stable range for training."""
    volume = volume.astype(np.float32)
    if volume.size == 0:
        return volume

    v_min = np.percentile(volume, 1)
    v_max = np.percentile(volume, 99)
    if v_max <= v_min:
        return volume

    volume = np.clip(volume, v_min, v_max)
    volume = (volume - v_min) / (v_max - v_min + 1e-8)
    return volume


def get_tumor_center_slice(seg_volume: np.ndarray) -> int:
    """Return the z-index containing the largest tumor region."""
    if seg_volume.ndim != 3:
        raise ValueError("Expected a 3D segmentation volume.")

    tumor_pixels_per_slice = np.sum(seg_volume > 0, axis=(0, 1))
    if np.all(tumor_pixels_per_slice == 0):
        return seg_volume.shape[2] // 2
    return int(np.argmax(tumor_pixels_per_slice))


def build_2_5d_tensor(flair: np.ndarray, t1ce: np.ndarray, t2: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Construct a 9-channel 2.5D tensor from three MRI modalities."""
    z_center = get_tumor_center_slice(seg)
    z_above = max(0, z_center - 1)
    z_below = min(seg.shape[2] - 1, z_center + 1)

    modality_slices = {
        "flair": [flair[:, :, z_above], flair[:, :, z_center], flair[:, :, z_below]],
        "t1ce": [t1ce[:, :, z_above], t1ce[:, :, z_center], t1ce[:, :, z_below]],
        "t2": [t2[:, :, z_above], t2[:, :, z_center], t2[:, :, z_below]],
    }

    slices: List[np.ndarray] = []
    for modality in ["flair", "t1ce", "t2"]:
        slices.extend(modality_slices[modality])

    tensor = np.stack(slices, axis=0).astype(np.float32)
    return tensor


def build_delta_tensor(baseline: np.ndarray, post_treatment: np.ndarray) -> np.ndarray:
    """Build a model-compatible longitudinal tensor from two processed scans.

    Both arrays must use the existing ``(9, H, W)`` 2.5D representation.  The
    subtraction is performed after each scan has already been independently
    normalized, which keeps scanner brightness changes from dominating the
    longitudinal signal.
    """
    baseline = np.asarray(baseline, dtype=np.float32)
    post_treatment = np.asarray(post_treatment, dtype=np.float32)
    if baseline.shape != post_treatment.shape:
        raise ValueError(
            "Baseline and post-treatment tensors must have the same shape; "
            f"received {baseline.shape} and {post_treatment.shape}."
        )
    if baseline.ndim != 3 or baseline.shape[0] != 9:
        raise ValueError("Expected longitudinal tensors with shape (9, H, W).")
    return post_treatment - baseline


def prepare_longitudinal_input(
    baseline: np.ndarray, post_treatment: np.ndarray
) -> np.ndarray:
    """Prepare a baseline/post-treatment pair for the existing Attention U-Net."""
    return build_delta_tensor(baseline, post_treatment)


def find_braTS_patient_dirs(root_dir: str) -> List[str]:
    """Return patient directories inside the raw BraTS training dataset folder."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"BraTS dataset root does not exist: {root_dir}")

    patient_dirs = []
    for path in sorted(root.iterdir()):
        if path.is_dir():
            patient_dirs.append(str(path))
    return patient_dirs


def get_modality_paths(patient_dir: str) -> Dict[str, str]:
    """Find BraTS MRI and segmentation files for a patient directory."""
    patient_path = Path(patient_dir)
    files = {}

    for file in patient_path.iterdir():
        if not file.is_file():
            continue
        name = file.name.lower()
        if "flair" in name and name.endswith(".nii.gz"):
            files["flair"] = str(file)
        elif "t1ce" in name and name.endswith(".nii.gz"):
            files["t1ce"] = str(file)
        elif "t2" in name and name.endswith(".nii.gz"):
            files["t2"] = str(file)
        elif "seg" in name and name.endswith(".nii.gz"):
            files["seg"] = str(file)

    required = {"flair", "t1ce", "t2", "seg"}
    missing = sorted(required - files.keys())
    if missing:
        raise FileNotFoundError(f"Missing BraTS files in {patient_dir}: {missing}")

    return files


def process_patient(patient_dir: str) -> np.ndarray:
    """Load one BraTS patient and return the normalized 9-channel 2.5D tensor."""
    paths = get_modality_paths(patient_dir)

    flair = normalize_volume(load_nifti_volume(paths["flair"]))
    t1ce = normalize_volume(load_nifti_volume(paths["t1ce"]))
    t2 = normalize_volume(load_nifti_volume(paths["t2"]))
    seg = load_nifti_volume(paths["seg"])

    tensor = build_2_5d_tensor(flair, t1ce, t2, seg)
    return tensor


def process_dataset(raw_root: str, output_dir: str) -> List[str]:
    """Process each patient in the BraTS dataset and save the processed arrays."""
    patient_dirs = find_braTS_patient_dirs(raw_root)
    saved_paths: List[str] = []

    os.makedirs(output_dir, exist_ok=True)

    for patient_dir in patient_dirs:
        patient_name = Path(patient_dir).name
        try:
            processed = process_patient(patient_dir)
            save_path = os.path.join(output_dir, f"{patient_name}_processed.npy")
            np.save(save_path, processed)
            segmentation = load_nifti_volume(get_modality_paths(patient_dir)["seg"])
            center_slice = get_tumor_center_slice(segmentation)
            mask = (segmentation[:, :, center_slice] > 0).astype(np.uint8)
            mask_path = os.path.join(output_dir, f"{patient_name}_mask.npy")
            np.save(mask_path, mask)
            saved_paths.append(save_path)
        except FileNotFoundError:
            continue

    return saved_paths


def save_processed_sample(array: np.ndarray, save_path: str) -> None:
    """Save the processed patient array to disk."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, array)
