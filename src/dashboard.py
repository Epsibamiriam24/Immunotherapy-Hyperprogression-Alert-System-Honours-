
from __future__ import annotations

import numpy as np


def calculate_delta_variance(
    unc_map_base: np.ndarray,
    unc_map_post: np.ndarray,
    mask_post: np.ndarray,
    noise_filter: float = 0.001,
) -> tuple[np.ndarray, int, int, float]:

    """Calculate the masked post-minus-baseline uncertainty divergence."""

    unc_map_base = np.asarray(unc_map_base, dtype=np.float32)
    unc_map_post = np.asarray(unc_map_post, dtype=np.float32)
    mask_post = np.asarray(mask_post, dtype=bool)

    if unc_map_base.shape != unc_map_post.shape or unc_map_post.shape != mask_post.shape:
        raise ValueError(
            "Baseline uncertainty, post-treatment uncertainty, "
            "and mask must have matching shapes."
        )

    delta_variance_map = unc_map_post - unc_map_base

    masked_delta = delta_variance_map * mask_post

    expansion_voxels = int(
        np.count_nonzero(masked_delta > noise_filter)
    )

    consolidation_voxels = int(
        np.count_nonzero(masked_delta < -noise_filter)
    )

    total_mask_pixels = int(
        np.count_nonzero(mask_post)
    )

    if total_mask_pixels == 0:

        net_divergence_index = 0.0

    else:

        net_divergence_index = (
            expansion_voxels - consolidation_voxels
        ) / total_mask_pixels

    return (
        delta_variance_map,
        expansion_voxels,
        consolidation_voxels,
        float(net_divergence_index)
    )


def compute_spatiotemporal_divergence(
    unc_map_baseline: np.ndarray,
    unc_map_post: np.ndarray,
    mask_post: np.ndarray,
) -> tuple[np.ndarray, int, int, float]:

    """Backward-compatible name for the delta-variance calculation."""

    return calculate_delta_variance(
        unc_map_baseline,
        unc_map_post,
        mask_post
    )


def render_spatiotemporal_ui(
    has_baseline: bool,
    unc_map_base: np.ndarray | None,
    unc_map_post: np.ndarray,
    mask_post: np.ndarray,
    vol_delta: float | None,
) -> None:

    """Render longitudinal uncertainty metrics and volume-aware triage."""

    import matplotlib.pyplot as plt
    import streamlit as st

    st.markdown("---")

    st.subheader(
        "Spatiotemporal Uncertainty Divergence Tracking"
    )

    if not has_baseline or unc_map_base is None:

        st.info(
            "Upload a same-patient baseline array "
            "to activate Delta-Variance Tracking."
        )

        return

    delta_var, expansion, consolidation, net_index = calculate_delta_variance(
        unc_map_base,
        unc_map_post,
        mask_post
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Doubt expansion area",
        f"{expansion} voxels"
    )

    metric2.metric(
        "Doubt consolidation area",
        f"{consolidation} voxels"
    )

    metric3.metric(
        "Net divergence index",
        f"{net_index:.4f}"
    )

    display_delta = np.abs(delta_var) * mask_post

    figure, axis = plt.subplots(figsize=(6, 4))

    image = axis.imshow(
        delta_var * mask_post,
        cmap="coolwarm",
        vmin=-0.01,
        vmax=0.01
    )

    axis.set_title(
        "Delta-Variance Map (post − baseline)"
    )

    axis.axis("off")

    figure.colorbar(
        image,
        ax=axis,
        fraction=0.046,
        pad=0.04
    )

    st.pyplot(
        figure,
        clear_figure=True
    )

    if vol_delta is not None and vol_delta > 20.0:

        if net_index < 0.0:

            st.error(
                "CRITICAL TRIAGE: aggressive-growth signature detected."
            )

            st.caption(
                "Volume increased while uncertainty consolidated. "
                "Refer for multidisciplinary review and confirm "
                "with clinical/radiological assessment."
            )

        else:

            st.success(
                "CLINICAL MONITORING: inflammatory-growth signature detected."
            )

            st.caption(
                "Volume increased while uncertainty expanded. "
                "Continue protocol-defined monitoring and clinical review."
            )

    else:

        st.info(
            "Stable longitudinal profile within the configured growth interval."
        )


def tumor_volume(
    mask: np.ndarray,
    voxel_volume_mm3: float = 1.0
) -> float:

    """Estimate segmented tumor volume in mm³ from a binary mask."""

    if voxel_volume_mm3 <= 0:

        raise ValueError(
            "voxel_volume_mm3 must be positive."
        )

    return float(
        np.count_nonzero(mask) * voxel_volume_mm3
    )


def volume_delta_percent(
    baseline_mask: np.ndarray,
    post_mask: np.ndarray,
    voxel_volume_mm3: float = 1.0,
) -> float:

    """Return percentage change in predicted tumor volume."""

    baseline_volume = tumor_volume(
        baseline_mask,
        voxel_volume_mm3
    )

    post_volume = tumor_volume(
        post_mask,
        voxel_volume_mm3
    )

    if baseline_volume == 0:

        return 0.0 if post_volume == 0 else float("inf")

    return float(
        (post_volume - baseline_volume) / baseline_volume * 100.0
    )


def triage_decision(
    volume_delta: float,
    max_uncertainty: float,
    threshold: float = 0.15
) -> dict:

    """Combine longitudinal growth and uncertainty into a clinician-facing tier."""

    uncertainty_high = max_uncertainty > threshold

    growth_high = (
        np.isfinite(volume_delta)
        and volume_delta >= 50.0
    )

    if uncertainty_high and growth_high:

        return {
            "level": "CRITICAL",
            "label": "Critical Alert",
            "recommendation": (
                "Flag for hyperprogression review "
                "and short-interval rescanning."
            ),
        }

    if uncertainty_high or growth_high:

        return {
            "level": "HIGH",
            "label": "High-Risk Triage",
            "recommendation": (
                "Review model output with the multidisciplinary team."
            ),
        }

    return {
        "level": "STABLE",
        "label": "Stable / Expected Uncertainty",
        "recommendation": (
            "Continue routine clinical and imaging follow-up."
        ),
    }


def generate_alert_message(
    max_uncertainty: float
) -> str:

    """Return a risk message based on the uncertainty threshold."""

    if max_uncertainty > 0.15:

        return (
            "CRITICAL ALERT: High border uncertainty signature detected."
        )

    return (
        "Tissue profile stable: low border uncertainty variance."
    )


def risk_decision(
    max_uncertainty: float,
    threshold: float = 0.15
) -> bool:

    """Return True when the patient is flagged as high risk."""

    return max_uncertainty > threshold
