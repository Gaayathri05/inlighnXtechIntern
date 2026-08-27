# ❤️ Heart Disease (CHD) Risk Prediction System

An end-to-end Machine Learning application that predicts a patient's 10-year risk of Coronary Heart Disease (CHD) using clinical and lifestyle data, built using the Framingham Heart Study dataset. Developed during the Machine Learning internship at InLighnX Global Pvt. Ltd., Bangalore.

## 📌 Project Overview

Cardiovascular disease is one of the leading causes of death worldwide, and early risk identification can significantly improve preventive care outcomes. This project uses supervised Machine Learning to estimate a patient's probability of developing coronary heart disease within the next 10 years, based on well-established clinical risk factors from the Framingham Heart Study — one of the most widely used epidemiological datasets in cardiovascular research.

The application takes in patient health parameters and returns:
- CHD Risk Prediction (Likely / Not Likely)
- Risk Probability Score
- Model Evaluation Metrics & Visual Insights

## 🎯 Problem Statement

Clinicians and health systems often lack quick, data-driven tools to flag high-risk patients before symptoms escalate. Key risk indicators such as smoking, blood pressure, cholesterol, and glucose levels are individually known contributors to heart disease, but their combined effect is harder to assess manually.

A predictive model helps by:
- Flagging high-risk patients early for preventive screening
- Supporting doctors with a quantifiable risk probability, not just a binary flag
- Identifying which health parameters contribute most to risk
- Enabling lifestyle-intervention recommendations before disease onset

## 🛠️ Technologies Used

- Python
- Pandas, NumPy — data loading and preprocessing
- Scikit-learn — model training, scaling, evaluation
- Logistic Regression — core prediction model
- Matplotlib — data visualization (class distribution, correlation heatmap)
- Jupyter/VS Code, Git & GitHub — development and version control

## 📊 Dataset

**Dataset Name:** Framingham Heart Study Dataset (`framingham.csv`)

Contains patient clinical and lifestyle attributes including:
- Sex, Age
- Current Smoker, Cigarettes per Day
- BP Medication use, Prevalent Stroke, Prevalent Hypertension, Diabetes
- Total Cholesterol, Systolic BP, Diastolic BP
- BMI, Heart Rate, Glucose
- **Target:** TenYearCHD (10-year risk of coronary heart disease)

## ⚙️ Machine Learning Pipeline

1. **Data Collection** — Load the Framingham dataset (`framingham.csv`)
2. **Data Cleaning** — Drop the non-predictive `education` column, rename target column to `chd`, and remove rows with missing values
3. **Feature/Target Split** — Separate the 14 clinical features from the `chd` target label
4. **Feature Scaling** — Standardize all features using `StandardScaler` for consistent model input
5. **Train-Test Split** — 70/30 stratified split to preserve class balance across CHD-positive and CHD-negative cases
6. **Model Training** — Fit a Logistic Regression classifier on the scaled training data
7. **Model Evaluation** — Assess performance using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC
8. **Visualization** — Plot CHD class distribution and an annotated feature correlation heatmap to interpret risk-factor relationships
9. **Real-Time Prediction** — Accept custom patient input, scale it using the fitted scaler, and output both a risk classification and probability score

## 📈 Model Evaluation Metrics

The model is evaluated using:
- Accuracy Score
- Precision & Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

## 📥 Input Features

The model accepts 14 patient parameters:

Sex (male), Age, Current Smoker, Cigarettes per Day, BP Medication, Prevalent Stroke, Prevalent Hypertension, Diabetes, Total Cholesterol, Systolic BP, Diastolic BP, BMI, Heart Rate, Glucose

## 📤 Output

**Example Output:**
```json
{
    "prediction": 1,
    "probability": 0.7421
}
```

**Prediction:** Heart Disease Likely to Occur
**Probability:** 74.21%

## 💡 Features

- End-to-end supervised ML pipeline (cleaning → scaling → training → evaluation)
- Real-time, single-patient risk prediction via console input
- Probability-based risk scoring, not just binary classification
- Data visualization for class imbalance and feature correlation
- Reusable, well-structured Python scripts (data pipeline separated from prediction interface)

## 🔮 Future Enhancements

- Deploy as a REST API (FastAPI/Flask) for integration with a web dashboard
- Add SHAP-based explainability to show which factors drove each prediction
- Compare Logistic Regression against Random Forest / XGBoost for improved accuracy
- Handle missing values with imputation instead of row-dropping to retain more data
- Build a simple frontend for healthcare-staff-friendly data entry

## 👩‍💻 Author

**Gaayathri Karthikeyan**
B.Tech Artificial Intelligence & Data Science, Saranathan College of Engineering
Machine Learning Intern — InLighnX Global Pvt. Ltd., Bangalore
GitHub: github.com/Gaayathri05/inlighnXtechIntern
