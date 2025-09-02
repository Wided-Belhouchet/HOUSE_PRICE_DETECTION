# ======================
# 1. Import libraries
# ======================
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

# ======================
# 2. Load data
# ======================
df_train = pd.read_csv("data/train.csv")
df_test = pd.read_csv("data/test.csv")

print("Train data:", df_train.shape)
print("Test data:", df_test.shape)

# ======================
# 3. Split features / target
# ======================
X = df_train.drop("SalePrice", axis=1)
y = df_train["SalePrice"]

# ======================
# 4. Identify numerical / categorical features
# ======================
num_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_features = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric features:", len(num_features))
print("Categorical features:", len(cat_features))

# ======================
# 5. Preprocessing
# ======================
# Numeric pipeline: imputation (mean) + scaling
num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Categorical pipeline: imputation (most frequent) + one-hot encoding
cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features)
    ]
)

# ======================
# 6. Create Pipeline (Preprocessing + Model)
# ======================
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(random_state=42))
])

# ======================
# 7. Train-test split
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 8. GridSearchCV (on pipeline directly)
# ======================
param_grid = {
    "model__n_estimators": [100, 200, 500],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.01, 0.1, 0.2]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("✅ Meilleurs paramètres :", grid.best_params_)
print("✅ Meilleur score CV :", grid.best_score_)

# ======================
# 9. Final evaluation
# ======================
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("🔹 R² :", r2_score(y_test, y_pred))
print("🔹 MAE :", mean_absolute_error(y_test, y_pred))
print("🔹 RMSE :", np.sqrt(mean_squared_error(y_test, y_pred)))

# ========================================================================
# 10. Sauvegarder le pipeline complet dans un fichier .pkl
# ========================================================================

joblib.dump(best_model, "house_price_model.pkl")
print("✅ Modèle sauvegardé sous 'house_price_model.pkl'")
