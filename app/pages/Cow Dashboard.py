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
import matplotlib.dates as mdates
from datetime import datetime

from src.database import records_db
from src.gait_lameness.pipeline import GaitLamenessPipeline
from src.behavior_monitoring.pipeline import BehaviorMonitoringPipeline
from src.explainability.xai_visualization import overlay_gradcam_on_signals

from src.config.settings import DEVICE, DEFAULT_BEHAVIOR_ARCHITECTURE, BEHAVIOR_FEATURE_NAMES

records_db.init_db()

# =========================================================
# CACHE PIPELINES
# =========================================================

@st.cache_resource
def load_gait_pipeline():
    return GaitLamenessPipeline(device=DEVICE)


@st.cache_resource
def load_behavior_pipeline(architecture):
    return BehaviorMonitoringPipeline(architecture=architecture, device=DEVICE)

# =========================================================
# UI
# =========================================================

st.title("📋 Cow Dashboard")
st.write("Long-term health record: identity, breed, gait/lameness trend, and behavior history.")

cows = records_db.get_all_cows()

if not cows:
    st.info("No cows enrolled yet. Go to the Facial Recognition page to enroll one.")
    st.stop()

cow_ids = [c["cow_id"] for c in cows]

selected_cow_id = st.selectbox("Select Cow", cow_ids)

record = records_db.get_full_cow_record(selected_cow_id)
profile = record["profile"]
gait_hist = record["gait_history"]
behavior_hist = record["behavior_history"]

# =========================================================
# PROFILE CARD
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Cow ID", profile["cow_id"])
with col2:
    st.metric("Breed", profile["breed"] or "Unknown")
with col3:
    st.metric("Enrolled", profile["enrolled_date"][:10])

if profile["notes"]:
    st.caption(profile["notes"])

st.divider()

# =========================================================
# GAIT / LAMENESS TREND
# =========================================================

st.subheader("Gait & Lameness Trend")

if gait_hist:

    timestamps = [datetime.fromisoformat(r["timestamp"]) for r in gait_hist]
    confidences = [r["lameness_confidence"] for r in gait_hist]
    labels = [r["lameness_label"] for r in gait_hist]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(timestamps, confidences, marker="o")

    for x, y, label in zip(timestamps, confidences, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, rotation=20)

    ax.set_ylabel("Lameness Confidence")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()

    st.pyplot(fig)

    with st.expander("Full gait/lameness log"):
        st.table([
            {
                "Timestamp": r["timestamp"],
                "Lameness": r["lameness_label"],
                "Confidence": f"{r['lameness_confidence']*100:.1f}%",
                "Source": r["source_file"],
            }
            for r in reversed(gait_hist)
        ])
else:
    st.caption("No gait/lameness readings logged yet.")

# =========================================================
# LOG NEW GAIT READING
# =========================================================

with st.expander("Log a new gait/lameness reading for this cow"):

    gait_file = st.file_uploader("Upload NPZ File", type=["npz"], key="dashboard_gait_upload")

    if gait_file is not None and st.button("Run & Log Gait Analysis"):

        with tempfile.NamedTemporaryFile(delete=False, suffix=".npz") as tmp_file:
            tmp_file.write(gait_file.read())
            temp_path = tmp_file.name

        try:
            with st.spinner("Running gait pipeline..."):
                gait_pipeline = load_gait_pipeline()
                result = gait_pipeline.predict(temp_path, cow_id=selected_cow_id)

            st.success(f"Logged: {result.lameness_label} ({result.lameness_confidence*100:.1f}%)")
            st.rerun()

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

st.divider()

# =========================================================
# BEHAVIOR HISTORY
# =========================================================

st.subheader("Behavior History")

if behavior_hist:
    st.table([
        {
            "Timestamp": r["timestamp"],
            "Behavior": r["behavior_label"],
            "Confidence": f"{r['confidence']*100:.1f}%",
            "Model": r["model_used"],
        }
        for r in reversed(behavior_hist)
    ])
else:
    st.caption("No behavior readings logged yet.")

# =========================================================
# LOG NEW BEHAVIOR READING
# =========================================================

with st.expander("Log a new behavior reading for this cow"):

    architecture = st.selectbox(
        "Architecture", ["cnn_lstm", "cnn_gru", "transformer"],
        index=["cnn_lstm", "cnn_gru", "transformer"].index(DEFAULT_BEHAVIOR_ARCHITECTURE)
    )

    behavior_file = st.file_uploader("Upload NPZ File", type=["npz"], key="dashboard_behavior_upload")

    if behavior_file is not None and st.button("Run & Log Behavior Analysis"):

        with tempfile.NamedTemporaryFile(delete=False, suffix=".npz") as tmp_file:
            tmp_file.write(behavior_file.read())
            temp_path = tmp_file.name

        try:
            with st.spinner("Running behavior pipeline..."):
                behavior_pipeline = load_behavior_pipeline(architecture)
                result = behavior_pipeline.predict(temp_path, cow_id=selected_cow_id)

            st.success(f"Logged: {result.behavior_label} ({result.confidence*100:.1f}%)")

            # st.rerun() below immediately restarts the script, so a plot
            # drawn here would never actually render -- stash it in
            # session_state and draw it after the rerun instead (see the
            # "Grad-CAM" block right below this expander).
            if result.gradcam is not None:
                st.session_state["last_behavior_gradcam"] = {
                    "cow_id": selected_cow_id,
                    "gradcam": result.gradcam,
                    "signal": result.representative_signal,
                    "label": result.behavior_label,
                    "window_index": result.representative_window_index,
                    "num_windows": result.num_windows,
                }

            st.rerun()

        except FileNotFoundError as e:
            st.error(str(e))

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

# =========================================================
# GRAD-CAM FOR THE MOST RECENTLY LOGGED BEHAVIOR READING
# =========================================================

_last_gradcam = st.session_state.get("last_behavior_gradcam")

if _last_gradcam is not None and _last_gradcam["cow_id"] == selected_cow_id:

    st.subheader("Behavior Grad-CAM (most recent reading)")
    st.caption(
        f"Explains window {_last_gradcam['window_index'] + 1} of "
        f"{_last_gradcam['num_windows']} -- the first window that matched "
        f"the logged majority-vote behavior ({_last_gradcam['label']}). "
        "Red-shaded regions are the timesteps the model relied on most."
    )

    fig = overlay_gradcam_on_signals(
        _last_gradcam["signal"],
        _last_gradcam["gradcam"],
        _last_gradcam["label"],
        feature_names=BEHAVIOR_FEATURE_NAMES,
    )
    st.pyplot(fig)

    if st.button("Dismiss Grad-CAM"):
        del st.session_state["last_behavior_gradcam"]
        st.rerun()
