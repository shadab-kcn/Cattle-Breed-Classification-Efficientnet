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
import matplotlib.pyplot as plt

from src.facial_recognition.pipeline import FacialRecognitionPipeline
from src.database import records_db

from src.config.settings import DEVICE

# =========================================================
# CACHE PIPELINE
# =========================================================

@st.cache_resource
def load_pipeline():
    return FacialRecognitionPipeline(device=DEVICE)

pipeline = load_pipeline()

# =========================================================
# UI
# =========================================================

st.title("🙂 Facial Recognition")
st.write(
    "Identify a known cow from its face, or enroll a new cow into the system. "
    "Breed is attached as metadata, not used to decide identity."
)

tab_identify, tab_enroll = st.tabs(["Identify", "Enroll New Cow"])

# =========================================================
# IDENTIFY TAB
# =========================================================

with tab_identify:

    uploaded_file = st.file_uploader(
        "Upload a cow face image", type=["jpg", "jpeg", "png"], key="identify_upload"
    )

    if uploaded_file is not None:

        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        if st.button("Identify Cow"):

            file_extension = uploaded_file.name.split(".")[-1]

            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_path = tmp_file.name

            try:
                with st.spinner("Running facial recognition..."):
                    result = pipeline.identify(temp_path, image_source=uploaded_file.name)

                if result.is_known:
                    st.success(f"Recognized: {result.cow_id}")
                    st.info(f"Similarity: {result.similarity * 100:.2f}%")
                else:
                    st.warning(
                        f"No confident match found (best similarity: {result.similarity * 100:.2f}%). "
                        "This may be a new cow -- use the 'Enroll New Cow' tab."
                    )

                if result.breed:
                    st.write(f"**Breed (metadata):** {result.breed} "
                             f"({result.breed_confidence:.2f}% confidence)")

                if result.gradcam is not None:
                    st.subheader("Grad-CAM (what the model focused on)")
                    fig, ax = plt.subplots()
                    ax.imshow(result.gradcam, cmap="jet")
                    ax.axis("off")
                    st.pyplot(fig)

                # -----------------------------------------------
                # PULL STORED HISTORY FOR THIS COW
                # -----------------------------------------------

                if result.is_known:

                    record = records_db.get_full_cow_record(result.cow_id)

                    st.subheader("Health Record Summary")

                    profile = record["profile"]
                    st.write(f"Enrolled: {profile['enrolled_date']}")
                    if profile["notes"]:
                        st.caption(profile["notes"])

                    gait_hist = record["gait_history"]
                    behavior_hist = record["behavior_history"]

                    if gait_hist:
                        latest = gait_hist[-1]
                        st.write(
                            f"Latest lameness status: **{latest['lameness_label']}** "
                            f"({latest['lameness_confidence'] * 100:.1f}% confidence, "
                            f"logged {latest['timestamp']})"
                        )
                    else:
                        st.caption("No gait/lameness history logged yet.")

                    if behavior_hist:
                        latest = behavior_hist[-1]
                        st.write(
                            f"Latest behavior: **{latest['behavior_label']}** "
                            f"(logged {latest['timestamp']})"
                        )
                    else:
                        st.caption("No behavior history logged yet.")

                    st.page_link(
                        "pages/Cow Dashboard.py",
                        label="View full history on Cow Dashboard ->"
                    )

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

# =========================================================
# ENROLL TAB
# =========================================================

with tab_enroll:

    st.write("Register a new cow. Upload several face images (different angles/lighting work best).")

    new_cow_id = st.text_input("Cow ID (e.g. cow_044)")
    notes = st.text_area("Notes (optional)")

    enroll_files = st.file_uploader(
        "Upload face images", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True, key="enroll_upload"
    )

    if enroll_files:
        st.image(enroll_files, width=120)

    if st.button("Enroll Cow"):

        if not new_cow_id.strip():
            st.error("Please enter a Cow ID.")
        elif not enroll_files:
            st.error("Please upload at least one image.")
        elif records_db.cow_exists(new_cow_id.strip()):
            st.error(f"Cow ID '{new_cow_id.strip()}' already exists.")
        else:
            temp_paths = []
            try:
                for f in enroll_files:
                    ext = f.name.split(".")[-1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp_file:
                        tmp_file.write(f.getvalue())
                        temp_paths.append(tmp_file.name)

                with st.spinner("Enrolling cow..."):
                    result = pipeline.enroll(
                        cow_id=new_cow_id.strip(),
                        image_paths=temp_paths,
                        notes=notes.strip() or None
                    )

                st.success(f"Enrolled {result.cow_id} successfully.")
                if result.breed:
                    st.info(f"Detected breed: {result.breed} ({result.breed_confidence:.2f}%)")

            finally:
                for p in temp_paths:
                    if os.path.exists(p):
                        os.remove(p)
