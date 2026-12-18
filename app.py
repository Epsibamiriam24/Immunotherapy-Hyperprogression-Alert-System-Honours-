
from pathlib import Path

import numpy as np
import streamlit as st
import torch

from src.dashboard import (
    generate_alert_message,
    render_spatiotemporal_ui,
    risk_decision,
    triage_decision,
    volume_delta_percent,
)

from src.model import build_attention_unet

from src.uncertainty import (
    compute_risk_score,
    compute_variance_map,
    monte_carlo_dropout_predict,
)


# --------------------------------------------------
# 1. LOAD TRAINED ATTENTION U-NET MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(checkpoint_mtime: int):

    model = build_attention_unet()

    checkpoint_path = Path("checkpoints") / "attention_unet.pt"

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


# --------------------------------------------------
# 2. STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hyperprogression Alert System",
    layout="wide"
)

st.title("🛡️ Hyperprogression Early-Warning Dashboard")

st.write(
    "Uncertainty-aware 2.5D Attention U-Net "
    "for glioma hyperprogression detection"
)

st.info(
    "Upload a post-treatment array, and optionally "
    "a baseline array, to view segmentation, delta maps, "
    "growth, and uncertainty."
)


# --------------------------------------------------
# 3. INPUT UPLOAD CONTROLS
# --------------------------------------------------

uploaded_file = st.sidebar.file_uploader(
    "Post-treatment .npy array",
    type=["npy"]
)

baseline_file = st.sidebar.file_uploader(
    "Optional baseline .npy array",
    type=["npy"]
)

voxel_volume = st.sidebar.number_input(
    "Voxel volume (mm³)",
    min_value=0.0001,
    value=1.0,
    step=0.1
)


# --------------------------------------------------
# 4. POST-TREATMENT INPUT PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    arr = np.load(uploaded_file).astype(np.float32)

    st.sidebar.success(
        f"Loaded array with shape: {arr.shape}"
    )

    # Check post-treatment array dimensions

    if arr.shape != (9, 240, 240):

        st.error(
            "Expected a preprocessed array "
            "with shape (9, 240, 240)."
        )

        st.stop()


    # --------------------------------------------------
    # 5. LOAD TRAINED MODEL
    # --------------------------------------------------

    checkpoint_path = Path("checkpoints") / "attention_unet.pt"

    model = load_model(
        checkpoint_path.stat().st_mtime_ns
    )

    inputs_arr = arr


    # --------------------------------------------------
    # 6. OPTIONAL BASELINE INPUT
    # --------------------------------------------------

    if baseline_file is not None:

        baseline_arr = np.load(
            baseline_file
        ).astype(np.float32)

        if baseline_arr.shape != arr.shape:

            st.error(
                f"Baseline shape {baseline_arr.shape} "
                f"must match post-treatment shape {arr.shape}."
            )

            st.stop()

        st.success(
            "Longitudinal delta input created: "
            "post-treatment − baseline."
        )


    # --------------------------------------------------
    # 7. POST-TREATMENT MONTE CARLO DROPOUT INFERENCE
    # --------------------------------------------------

    inputs = torch.from_numpy(
        inputs_arr
    ).unsqueeze(0).float()

    with torch.random.fork_rng(devices=[]):

        torch.manual_seed(42)

        predictions = monte_carlo_dropout_predict(
            model,
            inputs,
            runs=30
        )


    # Calculate mean prediction

    mean_prediction = (
        predictions.mean(dim=0)
        .squeeze()
        .numpy()
    )


    # Calculate uncertainty map

    uncertainty_map = (
        compute_variance_map(predictions)
        .squeeze()
    )


    # Calculate maximum uncertainty score

    max_uncertainty = compute_risk_score(
        uncertainty_map
    )


    # Normalize uncertainty map for display

    display_uncertainty = (
        uncertainty_map / max(max_uncertainty, 1e-8)
    )


    # Generate predicted tumor segmentation mask

    predicted_mask = (
        mean_prediction >= 0.5
    ).astype(np.float32)


    # --------------------------------------------------
    # 8. INITIALIZE LONGITUDINAL VARIABLES
    # --------------------------------------------------

    volume_delta = None

    baseline_uncertainty_map = None


    # --------------------------------------------------
    # 9. BASELINE MONTE CARLO DROPOUT INFERENCE
    # --------------------------------------------------

    if baseline_file is not None:

        with torch.random.fork_rng(devices=[]):

            torch.manual_seed(42)

            baseline_inputs = torch.from_numpy(
                baseline_arr
            ).unsqueeze(0).float()

            baseline_predictions = monte_carlo_dropout_predict(
                model,
                baseline_inputs,
                runs=30
            )


        # Generate baseline segmentation mask

        baseline_mask = (
            baseline_predictions.mean(dim=0)
            .squeeze()
            .numpy() >= 0.5
        )


        # Calculate baseline uncertainty

        baseline_uncertainty_map = (
            compute_variance_map(baseline_predictions)
            .squeeze()
        )


        # Calculate tumor volume percentage change

        volume_delta = volume_delta_percent(
            baseline_mask,
            predicted_mask,
            voxel_volume
        )


        # Generate triage decision

        triage = triage_decision(
            volume_delta,
            max_uncertainty
        )


    # --------------------------------------------------
    # 10. DISPLAY THREE MAIN VISUALIZATIONS
    # --------------------------------------------------

    col1, col2, col3 = st.columns(3)


    with col1:

        st.subheader("1. Structural MRI")

        st.image(
            arr[1],
            caption="Post-treatment structural slice",
            width="stretch"
        )


    with col2:

        st.subheader("2. Uncertainty Map")

        st.image(
            display_uncertainty,
            caption="Monte Carlo voxel doubt map (normalized for display)",
            width="stretch"
        )


    with col3:

        st.subheader("3. Predicted Tumor Mask")

        st.image(
            predicted_mask,
            caption="Attention U-Net segmentation",
            width="stretch"
        )


    # --------------------------------------------------
    # 11. DISPLAY METRICS
    # --------------------------------------------------

    metric_col1, metric_col2 = st.columns(2)


    with metric_col1:

        st.metric(
            "Maximum uncertainty",
            f"{max_uncertainty:.6f}"
        )


    with metric_col2:

        st.metric(
            "Predicted tumor volume delta",
            "Add baseline"
            if volume_delta is None
            else f"{volume_delta:+.1f}%"
        )


    # --------------------------------------------------
    # 12. HYPERPROGRESSION ALERT AND TRIAGE
    # --------------------------------------------------

    if volume_delta is not None and triage["level"] == "CRITICAL":

        st.error(
            f"🚨 {triage['label']}: "
            f"{triage['recommendation']}"
        )

    elif volume_delta is not None and triage["level"] == "HIGH":

        st.warning(
            f"⚠️ {triage['label']}: "
            f"{triage['recommendation']}"
        )

    elif volume_delta is not None:

        st.success(
            f"🟢 {triage['label']}: "
            f"{triage['recommendation']}"
        )

    elif risk_decision(max_uncertainty):

        st.error(
            generate_alert_message(max_uncertainty)
        )

    else:

        st.success(
            generate_alert_message(max_uncertainty)
        )


    # --------------------------------------------------
    # 13. RESEARCH DISCLAIMER
    # --------------------------------------------------

    if volume_delta is not None:

        st.caption(
            "Research decision-support output only; "
            "it is not a clinical diagnosis."
        )


    # --------------------------------------------------
    # 14. SPATIOTEMPORAL VISUALIZATION
    # --------------------------------------------------

    render_spatiotemporal_ui(
        has_baseline=baseline_file is not None,
        unc_map_base=baseline_uncertainty_map,
        unc_map_post=uncertainty_map,
        mask_post=predicted_mask.astype(bool),
        vol_delta=volume_delta,
    )
