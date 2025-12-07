# heart_chd.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)


# 1. Load dataset (save your file as framingham.csv)
data = pd.read_csv("framingham.csv")

# 2. Basic cleaning: drop education and rename target
if "education" in data.columns:
    data = data.drop(columns=["education"])
data = data.rename(columns={"TenYearCHD":"chd"})

# 3. Remove rows with missing values (if any)
data = data.dropna()

# 4. Features & target
X = data.drop("chd", axis=1)
y = data["chd"]
feature_names = X.columns.tolist()

# 5. Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train-test split (70/30). Try stratify; fallback if error.
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
except Exception:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )

# 7. Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 8. Predict & evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
print("F1-score :", f1)

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

# ROC-AUC if possible
if len(np.unique(y_test)) == 2:
    print("ROC-AUC  :", roc_auc_score(y_test, y_proba))
else:
    print("ROC-AUC  : cannot compute (test set lacks both classes)")

# 9. Simple plots (matplotlib)
plt.figure()
counts = data["chd"].value_counts().sort_index()
plt.bar(['No CHD (0)','CHD (1)'], counts.values)
plt.title("CHD distribution")
plt.show()

# Correlation matrix (annotated)
corr = data.corr()
plt.figure(figsize=(8,6))
plt.imshow(corr, vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i,j]:.2f}", ha='center', va='center', fontsize=7)
plt.title("Correlation matrix")
plt.tight_layout()
plt.show()

# 10. Example prediction
example = np.array([1,50,0,0,0,0,0,0,230,130,82,27.0,75,90]).reshape(1,-1)  # match feature order
example_scaled = scaler.transform(example)
pred = model.predict(example_scaled)[0]
proba = model.predict_proba(example_scaled)[0,1]
print("Example prediction -> class:", int(pred), "probability:", proba)
