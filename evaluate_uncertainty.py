from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dashboard import calculate_delta_variance, risk_decision, volume_delta_percent
from src.evaluate import dice_score, iou_score
from src.model import build_attention_unet
from src.uncertainty import compute_risk_score, compute_variance_map, monte_carlo_dropout_predict


def evaluate_auroc(results: pd.DataFrame, cohort_path: Path, results_dir: Path) -> None:
    """Evaluate the uncertainty threshold when confirmed clinical labels exist."""
    if not cohort_path.exists():
        print(f"Clinical cohort not supplied; AUROC skipped (expected: {cohort_path}).")
        return

    from sklearn.metrics import auc, roc_curve

    cohort = pd.read_csv(cohort_path)
    required = {"patient", "label"}
    missing = required - set(cohort.columns)
    if missing:
        raise ValueError(f"Clinical cohort is missing columns: {sorted(missing)}")
    merged = results.merge(cohort[["patient", "label"]], on="patient", how="inner")
    if merged["label"].nunique() < 2:
        print("AUROC skipped: the cohort must contain both labels 0 and 1.")
        return
    fpr, tpr, thresholds = roc_curve(merged["label"], merged["max_uncertainty"])
    roc_auc = auc(fpr, tpr)
    optimal_idx = int(np.argmax(tpr - fpr))
    optimal_threshold = float(thresholds[optimal_idx])
    print(f"Clinical AUROC: {roc_auc:.4f}")
    print(f"Data-driven uncertainty threshold: {optimal_threshold:.6f}")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("Uncertainty threshold validation")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(results_dir / "uncertainty_roc_curve.png", dpi=150)
    plt.close()
    pd.DataFrame(
        {"fpr": fpr, "tpr": tpr, "threshold": thresholds}
    ).to_csv(results_dir / "uncertainty_roc_curve.csv", index=False)
    (results_dir / "clinical_validation_summary.txt").write_text(
        f"AUROC: {roc_auc:.6f}\nOptimal threshold: {optimal_threshold:.6f}\nPatients: {len(merged)}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate uncertainty and optional longitudinal cohort validation.")
    parser.add_argument("--clinical-cohort", type=Path, default=Path("data/clinical_cohort.csv"))
    parser.add_argument("--baseline-dir", type=Path, default=None)
    args = parser.parse_args()
    processed_dir = Path("data/processed")
    checkpoint_path = Path("checkpoints/attention_unet.pt")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    model = build_attention_unet()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))

    rows = []
    for image_path in sorted(processed_dir.glob("*_processed.npy")):
        mask_path = image_path.with_name(image_path.name.replace("_processed.npy", "_mask.npy"))
        image = np.load(image_path).astype(np.float32)
        target = np.load(mask_path).astype(bool)
        inputs = torch.from_numpy(image).unsqueeze(0)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            samples = monte_carlo_dropout_predict(model, inputs, runs=30)

        mean_prediction = samples.mean(dim=0).squeeze().numpy()
        prediction = mean_prediction >= 0.5
        uncertainty_map = compute_variance_map(samples).squeeze()
        risk_score = compute_risk_score(uncertainty_map)

        volume_delta = np.nan
        doubt_expansion = np.nan
        doubt_consolidation = np.nan
        net_divergence = np.nan
        if args.baseline_dir is not None:
            baseline_path = args.baseline_dir / image_path.name
            if baseline_path.exists():
                baseline_image = np.load(baseline_path).astype(np.float32)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(42)
                    baseline_samples = monte_carlo_dropout_predict(
                        model, torch.from_numpy(baseline_image).unsqueeze(0), runs=30
                    )
                baseline_prediction = (baseline_samples.mean(dim=0).squeeze().numpy() >= 0.5)
                volume_delta = volume_delta_percent(baseline_prediction, prediction)
                baseline_uncertainty = compute_variance_map(baseline_samples).squeeze()
                _, doubt_expansion, doubt_consolidation, net_divergence = calculate_delta_variance(
                    baseline_uncertainty, uncertainty_map, prediction
                )

        rows.append(
            {
                "patient": image_path.stem.replace("_processed", ""),
                "dice": dice_score(prediction, target),
                "iou": iou_score(prediction, target),
                "max_uncertainty": risk_score,
                "high_risk_alert": risk_decision(risk_score),
                "predicted_pixels": int(prediction.sum()),
                "target_pixels": int(target.sum()),
                "predicted_volume_delta_percent": volume_delta,
                "doubt_expansion_voxels": doubt_expansion,
                "doubt_consolidation_voxels": doubt_consolidation,
                "net_divergence_index": net_divergence,
            }
        )

    results = pd.DataFrame(rows)
    output_path = results_dir / "uncertainty_evaluation.csv"
    results.to_csv(output_path, index=False)
    print(f"Evaluated patients: {len(results)}")
    print(f"Mean Dice: {results['dice'].mean():.4f}")
    print(f"Mean IoU: {results['iou'].mean():.4f}")
    print(f"Mean uncertainty: {results['max_uncertainty'].mean():.6f}")
    print(f"High-risk alerts: {int(results['high_risk_alert'].sum())}")
    print(f"Saved results to: {output_path}")
    evaluate_auroc(results, args.clinical_cohort, results_dir)
