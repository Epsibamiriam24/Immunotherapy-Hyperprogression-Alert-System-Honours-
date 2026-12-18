from __future__ import annotations

import numpy as np
import torch


def grad_cam(model, input_tensor: torch.Tensor, target_class: int = 0):
    """Placeholder Grad-CAM generator for the segmentation model."""
    model.eval()
    input_tensor = input_tensor.requires_grad_(True)

    activations = []
    gradients = []

    def save_activation(module, input, output):
        activations.append(output.detach())

    def save_gradient(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    # Hook to final bottleneck layer would normally be registered here.
    # This project skeleton intentionally keeps the logic explicit for later implementation.
    _ = save_activation, save_gradient

    logits = model(input_tensor)
    logits = logits[:, target_class, :, :]
    logits.sum().backward()

    heatmap = torch.abs(input_tensor.grad)
    heatmap = heatmap.mean(dim=1, keepdim=True)
    heatmap = torch.nn.functional.relu(heatmap)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return heatmap.detach().cpu().numpy()
