# Cattle Analysis System

## Overview

This project uses deep learning to analyze cattle images and videos.
Currently implemented module: **Breed Classification**.

The system is built with **PyTorch** for model training and **Streamlit** for the web interface.

## Features

* Breed classification of cattle from images
* Streamlit-based user interface
* Trained CNN model (Efficient Net B2)

## Project Structure

app/ – Streamlit UI
src/ – Model training and prediction code
models/ – Trained model file (.pth)

## How to Run

1. Install dependencies

```
pip install -r requirements.txt
```

2. Run the Streamlit app

```
streamlit run app/Home.py
```

3. Upload a cattle image to predict the breed.

## Detected Breeds

* Gir
* Holstein Friesian
* Sahiwal

🐄 Cow Gait & Lameness Detection System (Explainable AI)

An end-to-end deep learning system for detecting gait abnormalities and lameness in cattle using time-series motion data, with built-in explainability.

---

## 🚀 Features

- 🧠 **Gait Classification** using CNN + BiLSTM  
- ⚕️ **Lameness Detection** using MLP on learned embeddings  
- 🔍 **Explainable AI**
  - SHAP (feature importance)
  - Grad-CAM (temporal attention)
- 🖥️ **Interactive UI** (Streamlit-based)

---

## 🧠 Architecture


Raw Motion Data (.npz)
↓
CNN + BiLSTM (Gait Model)
↓
Learned Embedding (256-dim)
↓
MLP Classifier (Lameness Model)
↓
Prediction + Explanation


---

## 📊 Example Output


Gait: Moderate Lameness (98%)
Lameness: Moderate Lameness (91%)

Top Contributing Factors:

Time lowered lameness likelihood
Acceleration_X influenced prediction
Acceleration_Y influenced prediction

---

## ⚠️ Dataset Notice

This project uses the **CowScreeningDB dataset**, which is under strict licensing.

❌ Dataset is NOT included in this repository  
❌ Redistribution is not permitted  

---

## ⚙️ Setup

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

pip install -r requirements.txt


▶️ Run Pipeline
python run_pipeline.py


🖥️ Run UI
streamlit run app/main.py


📁 Project Structure
src/
  gait_lameness/
  explainability/

app/
  routes/

models/        (not included)
datasets/      (not included)


🔒 Notes
Pretrained models are excluded due to size constraints
Dataset is excluded due to licensing restrictions


👩‍💻 Author

Mohammad Shadab Khan
AI / Computer Vision Project
