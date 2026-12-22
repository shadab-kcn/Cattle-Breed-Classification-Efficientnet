import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st

st.set_page_config(page_title="Cattle Analysis System", layout="wide")

st.title("🐄 Cattle Analysis System")

st.write(
    """
    This system uses AI to analyze cattle using multiple modules:

    • Facial Recognition (identity)  
    • Breed Classification  
    • Gait Analysis & Lameness Detection  
    • Behavior Monitoring  
    • Cow Dashboard (long-term health record)
    """
)

st.markdown("### Select a Module")

col1, col2 = st.columns(2)

with col1:
    if st.button("🙂 Facial Recognition"):
        st.switch_page("pages/Facial Recognition.py")

    if st.button("🐄 Breed Classification"):
        st.switch_page("pages/Breed Classifier.py")

    if st.button("🚶 Gait Analysis and Lameness Detection"):
        st.switch_page("pages/Gait Lameness.py")

with col2:
    if st.button("📋 Cow Dashboard"):
        st.switch_page("pages/Cow Dashboard.py")
