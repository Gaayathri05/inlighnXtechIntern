# heart_predictor.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ===========================
# 1. Load and prepare dataset
# ===========================
data = pd.read_csv("framingham.csv")

# Drop unnecessary column
if "education" in data.columns:
    data = data.drop(columns=["education"])
data = data.rename(columns={"TenYearCHD":"chd"})
data = data.dropna()

X = data.drop("chd", axis=1)
y = data["chd"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ===========================
# 2. Take user input
# ===========================
print("\nEnter patient details below:")

# Order of features must match dataset
features = [
    "male","age","currentSmoker","cigsPerDay","BPMeds","prevalentStroke",
    "prevalentHyp","diabetes","totChol","sysBP","diaBP",
    "BMI","heartRate","glucose"
]

values = []
for f in features:
    val = float(input(f"Enter {f}: "))
    values.append(val)

# ===========================
# 3. Prediction
# ===========================
import pandas as pd

# Make DataFrame with correct column names
input_df = pd.DataFrame([values], columns=features)

# Scale the input
example_scaled = scaler.transform(input_df)

# Predict
pred = model.predict(example_scaled)[0]
proba = model.predict_proba(example_scaled)[0,1]

if pred == 1:
    print("\n⚠️ Heart Disease likely to occur!")
else:
    print("\n✅ No Heart Disease detected.")
print(f"Prediction probability: {proba:.4f}")