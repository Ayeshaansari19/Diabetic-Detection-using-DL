
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib, os

# ================================
# 1️⃣ Load Dataset
# ================================
df = pd.read_csv('../data/clinical/raw/diabetes.csv')

print(f"Loaded dataset with {df.shape[0]} samples and {df.shape[1]} columns")

# ================================
# 2️⃣ Split into Features & Labels
# ================================
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# ================================
# 3️⃣ Train-Test Split (No scaling)
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ================================
# 4️⃣ Train Balanced Random Forest
# ================================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# ================================
# 5️⃣ Evaluate
# ================================
train_acc = model.score(X_train, y_train) * 100
test_acc = model.score(X_test, y_test) * 100
print(f"✅ Training Accuracy: {train_acc:.2f}%")
print(f"✅ Testing Accuracy:  {test_acc:.2f}%")

# ================================
# 6️⃣ Save model
# ================================
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/pima_rf.pkl')

print("\n🎯 Model retrained (no scaling). Saved as '../models/pima_rf.pkl'")