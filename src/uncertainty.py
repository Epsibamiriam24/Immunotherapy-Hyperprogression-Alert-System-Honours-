from __future__ import annotations

import numpy as np
import torch


def monte_carlo_dropout_predict(model, inputs: torch.Tensor, runs: int = 30):
    """Run stochastic forward passes using active dropout."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            module.train()
    outputs = []

    with torch.no_grad():
        for _ in range(runs):
            out = model(inputs)
            outputs.append(torch.sigmoid(out).cpu())

    return torch.stack(outputs, dim=0)


def compute_variance_map(predictions: torch.Tensor) -> np.ndarray:
    """Compute voxel-wise predictive variance across runs."""
    variance = torch.var(predictions, dim=0)
    return variance.numpy()


def compute_mc_variance(model, input_tensor: torch.Tensor, num_passes: int = 30) -> np.ndarray:
    """Compute an epistemic uncertainty map using MC dropout.

    This is the reusable inference entry point for either a baseline or a
    post-treatment tensor. The model weights are unchanged; only dropout is
    enabled during the repeated forward passes.
    """
    if num_passes < 2:
        raise ValueError("num_passes must be at least 2 to calculate variance.")
    predictions = monte_carlo_dropout_predict(model, input_tensor, runs=num_passes)
    return np.squeeze(compute_variance_map(predictions))


def compute_risk_score(variance_map: np.ndarray) -> float:
    """Aggregate uncertainty into a single alert score."""
    return float(np.max(variance_map))
