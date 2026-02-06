import pandas as pd
from sklearn.preprocessing import StandardScaler
import os
os.chdir(r"C:\Users\saniy\OneDrive\Desktop\deeplearning\diabetic_ai")
import pandas as pd
df = pd.read_csv("data/clinical/raw/diabetes.csv")

# Replace zeros with median
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_with_zeros:
    df[col] = df[col].replace(0, df[col].median())

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.drop('Outcome', axis=1))
X_scaled = pd.DataFrame(X_scaled, columns=df.columns[:-1])
X_scaled['Outcome'] = df['Outcome']

# Save clean data
X_scaled.to_csv("data/processed/pima_clean.csv", index=False)
print(" Clean dataset saved at data/processed/pima_clean.csv")
