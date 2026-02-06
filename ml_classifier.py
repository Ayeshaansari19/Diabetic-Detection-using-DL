# ===============================================
# 💉 Phase 5 - ML Model for Clinical (PIMA) Dataset
# ===============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# ---------- Load cleaned dataset ----------
df = pd.read_csv("data/processed/pima_clean.csv")

print("✅ Loaded dataset successfully.")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# ---------- Split into features and target ----------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ---------- Split data ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Train model ----------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = rf.predict(X_test)

print("\n🔍 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")

# ---------- Plot confusion matrix ----------
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------- Save model ----------
joblib.dump(rf, "models/pima_rf.pkl")
print("\n💾 Model saved successfully at models/pima_rf.pkl")
