"""
train_model.py
Run this once to train and save the model:
    python train_model.py
Requires: cardekho_imputated.csv in the same folder.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("cardekho_imputated.csv", index_col=[0])
df.drop(["car_name", "brand"], axis=1, inplace=True)

# ── Features / target ─────────────────────────────────────────────────────────
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# ── Label-encode 'model' ──────────────────────────────────────────────────────
le = LabelEncoder()
X["model"] = le.fit_transform(X["model"])

# ── Column transformer ────────────────────────────────────────────────────────
num_features   = X.select_dtypes(exclude="object").columns.tolist()
onehot_columns = ["seller_type", "fuel_type", "transmission_type"]

preprocessor = ColumnTransformer([
    ("ohe", OneHotEncoder(drop="first"), onehot_columns),
    ("scaler", StandardScaler(), num_features),
], remainder="passthrough")

X_transformed = preprocessor.fit_transform(X)

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_transformed, y, test_size=0.2, random_state=42
)

# ── Best params from notebook (RF wins with R²=0.94 on test) ─────────────────
rf = RandomForestRegressor(
    n_estimators=1000,
    min_samples_split=2,
    max_features=7,
    max_depth=None,
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print(f"Test R²  : {r2_score(y_test, y_pred):.4f}")
print(f"Test MAE : ₹{mean_absolute_error(y_test, y_pred):,.0f}")

# ── Save artefacts ────────────────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Save model classes for the dropdown
model_classes = list(le.classes_)
with open("model_classes.pkl", "wb") as f:
    pickle.dump(model_classes, f)

print("\n✅ Saved: model.pkl, preprocessor.pkl, label_encoder.pkl, model_classes.pkl")