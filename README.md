# 🩺 Diabetes Prediction using K-Nearest Neighbors (KNN)

## 📌 Project Overview

This project uses Machine Learning to predict whether a patient is likely to have diabetes based on various health-related features.

The model is built using the K-Nearest Neighbors (KNN) algorithm and includes data preprocessing, feature scaling, hyperparameter tuning, and performance evaluation.

---

## 🎯 Objective

To develop a classification model that can predict diabetes status using patient medical information.

---

## 📊 Dataset

Dataset: Pima Indians Diabetes Dataset

Features:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target:

- 0 → No Diabetes
- 1 → Diabetes

---

## 🛠️ Data Preprocessing

Several medical features contained invalid zero values.

The following columns were cleaned:

- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI

Steps performed:

1. Replaced invalid zeros with NaN values.
2. Filled missing values using the median of each column.
3. Applied StandardScaler for feature normalization.

---

## 🤖 Model Used

### K-Nearest Neighbors (KNN)

Hyperparameter tuning was performed by testing values of K from 1 to 20.

Selected Model:

```python
KNeighborsClassifier(
    n_neighbors=12,
    weights='uniform',
    p=2
)
