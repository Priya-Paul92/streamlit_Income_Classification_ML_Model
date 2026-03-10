import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# ─── 1. Load Dataset ───────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("income_evaluation.csv")
df.columns = df.columns.str.strip()
df = df.drop_duplicates()

# Strip spaces from all string values (fixes get_dummies column mismatch)
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# ─── 2. Preprocessing ──────────────────────────────────────────────────────────
print("Preprocessing...")

# Log transform skewed columns
for col in ['capital-gain', 'capital-loss', 'fnlwgt']:
    df[col] = np.log1p(df[col])

# Outlier treatment (IQR Method)
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.where(df[col] > upper, upper, df[col])
    df[col] = np.where(df[col] < lower, lower, df[col])

# ─── 3. Feature Engineering ────────────────────────────────────────────────────
X = df.drop('income', axis=1)
y = df['income']

# Encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Feature scaling
scaler = StandardScaler()
X[X.select_dtypes(include=['float64', 'int64']).columns] = scaler.fit_transform(
    X.select_dtypes(include=['float64', 'int64'])
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── 4. Train Models ───────────────────────────────────────────────────────────
print("Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "SVM":                 SVC(random_state=42),
    "XGBoost":             XGBClassifier(use_label_encoder=False, eval_metric='logloss',
                                         n_estimators=300, max_depth=6,
                                         learning_rate=0.05, random_state=42),
}

# ─── 5. Save Models as .pkl ────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

results = {}
for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = round(acc * 100, 2)
    print(f"  ✅ {name} Accuracy: {acc*100:.2f}%")

# Save each model
joblib.dump(models["Logistic Regression"], "models/logistic_regression.pkl")
joblib.dump(models["Decision Tree"],       "models/decision_tree.pkl")
joblib.dump(models["Random Forest"],       "models/random_forest.pkl")
joblib.dump(models["SVM"],                 "models/svm.pkl")
joblib.dump(models["XGBoost"],             "models/xgboost.pkl")

# Save scaler, encoder, and feature columns too
joblib.dump(scaler,       "models/scaler.pkl")
joblib.dump(le,           "models/label_encoder.pkl")
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

print("\n✅ All models saved in /models folder!")
print("\n📊 Model Accuracies:")
for name, acc in results.items():
    print(f"   {name}: {acc}%")
