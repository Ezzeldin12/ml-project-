# 🏥 ML Project 1 — Medical Condition Prediction

> A multi-class machine learning app that predicts a patient's medical condition from health and lifestyle data, built with scikit-learn and Streamlit.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

---

## 📌 Overview

This project builds a **7-class medical condition classifier** that predicts which condition a patient has based on their health profile. The dataset contains features like age, BMI, blood pressure, activity level, and diet — and the model must distinguish between 7 distinct conditions.

A key challenge is the **class imbalance** in the training data, which is addressed using **SMOTE** (Synthetic Minority Over-sampling Technique). The full preprocessing pipeline — including scaling, encoding, and imputation — is saved separately and reloaded at prediction time, ensuring consistency between training and inference.

---

## 🩺 Predicted Conditions

| # | Condition |
|---|-----------|
| 1 | Arthritis |
| 2 | Asthma |
| 3 | Cancer |
| 4 | Diabetes |
| 5 | Healthy |
| 6 | Hypertension |
| 7 | Obesity |

---

## ✨ Features

- 🔬 **7-Class Classification** — distinguishes between 7 medical conditions
- ⚖️ **SMOTE Oversampling** — handles imbalanced classes during training
- 🧹 **Full Preprocessing Pipeline** — imputation, encoding, scaling (saved as `preprocessors.pkl`)
- 📊 **EDA Page** — visualize feature distributions and class balance
- 🖥️ **Interactive Prediction Form** — enter patient data and get an instant prediction
- 💾 **Saved Artifacts** — model and preprocessors saved as `.pkl` files for fast loading

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| App Framework | Streamlit | Interactive web UI |
| Machine Learning | scikit-learn | Classification model |
| Class Imbalance | imbalanced-learn (SMOTE) | Oversample minority classes |
| Data Processing | pandas, numpy | Data manipulation |
| Model Persistence | pickle | Save/load model and preprocessors |

---

## 📁 Project Structure

```
ml project 1/
├── Project_Description.py    # Home page — entry point
├── pages/
│   ├── 2_EDA.py              # Exploratory Data Analysis
│   └── 3_Prediction.py       # Patient input form + prediction
├── model1.pkl                # Trained classification model
├── preprocessors.pkl         # Saved scaler, encoders, imputers
├── train_model.py            # Script to retrain the model
├── make_preprocessors.py     # Script to rebuild preprocessors
├── dirty_v3_path.csv         # Training dataset
└── requirements.txt
```

---

## ⚙️ Setup & Run

**1. Navigate to the project folder**
```bash
cd "ml project 1"
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Launch the app**
```bash
streamlit run Project_Description.py
```

The app opens in your browser at **http://localhost:8501**

> The pre-trained model (`model1.pkl`) and preprocessors (`preprocessors.pkl`) are already included. To retrain from scratch, run `python train_model.py`.

---

## 📸 Screenshots

> _Add screenshots of the prediction form and EDA page here_
