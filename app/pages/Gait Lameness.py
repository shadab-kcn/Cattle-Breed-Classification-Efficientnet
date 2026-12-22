import os
import tempfile
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../../"
        )
    )
)


import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.gait_lameness.pipeline import GaitLamenessPipeline
from src.explainability.xai_visualization import (
    plot_gradcam_over_time,
    overlay_gradcam_on_signals
)

from src.config.settings import (
    CLASS_LABELS,
    FEATURE_NAMES,
    DEVICE
)

from utils.interpretation import (
    get_confidence_color
)

# =========================================================
# CACHE PIPELINE
# =========================================================

@st.cache_resource
def load_pipeline():

    return GaitLamenessPipeline(
        device=DEVICE
    )

pipeline = load_pipeline()

# =========================================================
# UI
# =========================================================

st.title("AI-Based Gait & Lameness Analysis")

uploaded_file = st.file_uploader(
    "Upload NPZ File",
    type=["npz"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".npz"
    ) as tmp_file:

        tmp_file.write(
            uploaded_file.read()
        )

        temp_path = tmp_file.name

    try:

        with st.spinner(
            "Running AI pipeline..."
        ):

            result = pipeline.predict(
                temp_path
            )

        gait_label = result.gait_label
        gait_conf = result.gait_confidence

        lame_label = result.lameness_label
        lame_conf = result.lameness_confidence

        shap_values = result.shap_values

        explanation = result.explanation
        input_signal = result.input_signal

        gradcam = result.gradcam


        # =====================================================
        # RESULTS
        # =====================================================

        st.subheader("Prediction")

        st.success(
            f"Lameness: {lame_label}"
        )

        st.info(
            f"Confidence: {lame_conf*100:.2f}%"
        )

        st.caption(
            f"Inference Time: {result.inference_time:.3f} seconds"
        )

        # =====================================================
        # EXPLANATION
        # =====================================================

        st.subheader("Explanation")

        st.write(explanation)

        # =====================================================
        # SHAP VISUALIZATION
        # =====================================================

        st.subheader("Top Latent Feature Importance (SHAP)")

        importance = np.abs(shap_values)

        top_k = 15

        top_idx = np.argsort(importance)[-top_k:][::-1]

        labels = [f"Latent {i}" for i in top_idx]

        values = importance[top_idx]

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(labels, values)

        ax.set_ylabel("SHAP Importance")

        ax.set_xlabel("Latent Embedding Dimension")

        plt.xticks(rotation=45)

        st.pyplot(fig)

        # =====================================================
        # GRAD-CAM
        # =====================================================

        st.subheader("Temporal Attention (Grad-CAM)")

        fig = overlay_gradcam_on_signals(
            input_signal,
            gradcam,
            lame_label
        )
        st.pyplot(fig)

    finally:

        try:
            os.remove(temp_path)

        except PermissionError:
            pass