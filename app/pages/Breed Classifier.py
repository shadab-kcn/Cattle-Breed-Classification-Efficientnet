import streamlit as st
from PIL import Image
import tempfile
import sys
import os
import torch

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "../../"
        )
    )
)

from src.breed_classification.predict import load_model, DEVICE
from src.breed_classification.gradcam import explain_breed_gradcam
from src.explainability.xai_visualization import plot_gradcam_image

# =========================================================
# CACHE MODEL
# =========================================================
@st.cache_resource
def load_cached_model():
    return load_model()

model, class_names, transform = load_cached_model()

# =========================================================
# UI
# =========================================================
st.title("Breed Classification")
st.write("Upload a cattle image to identify its breed.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

# =========================================================
# PREDICTION
# =========================================================
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict Breed"):
        file_extension = uploaded_file.name.split(".")[-1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name

        try:
            with st.spinner("Running breed classifier..."):
                breed, confidence, cam, display_image, pred_idx = explain_breed_gradcam(
                    temp_path, model, class_names, transform, DEVICE
                )

            if breed == "Unknown":
                st.warning("⚠️ This image does not match known cattle breeds.")
            else:
                if confidence < 60:
                    st.warning(
                        f"⚠️ Low confidence prediction ({confidence:.2f}%). "
                        "Try using a clearer cattle image."
                    )
                else:
                    st.success(f"Predicted Breed: {breed}")

                st.info(f"Confidence: {confidence:.2f}%")

            st.subheader("Grad-CAM (what the model focused on)")
            st.caption(
                "Regions the model relied on most for this prediction. "
                "If the highlighted area isn't the animal itself, treat the "
                "prediction with extra caution."
            )
            fig = plot_gradcam_image(display_image, cam)
            st.pyplot(fig)

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)