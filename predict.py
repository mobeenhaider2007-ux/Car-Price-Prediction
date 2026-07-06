import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create folders automatically
os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==========================================
# 1. Load Dataset
# ==========================================
df = pd.read_csv("car data.csv")

print("\n========== DATASET OVERVIEW ==========\n")
print(df.head())

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ==========================================
# Graph 1: Selling Price Distribution
# ==========================================
plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], bins=20, kde=True, color="skyblue")
plt.title("Selling Price Distribution")
plt.xlabel("Selling Price (Lakhs)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig("images/selling_price_distribution.png", dpi=300)
plt.close()

# ==========================================
# Graph 2: Correlation Heatmap
# ==========================================
plt.figure(figsize=(8,6))

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=300)
plt.close()

# ==========================================
# Feature Engineering
# ==========================================
current_year = 2026
df["Car_Age"] = current_year - df["Year"]

X = df.drop(columns=["Car_Name", "Year", "Selling_Price"])
y = df["Selling_Price"]

categorical_features = [
    "Fuel_Type",
    "Selling_type",
    "Transmission"
]

numerical_features = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Car_Age"
]

# ==========================================
# Preprocessing
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)

# ==========================================
# Pipeline
# ==========================================
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)

# ==========================================
# Train Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================================
# Train Model
# ==========================================
pipeline.fit(X_train, y_train)

print("\nModel training completed successfully!")

# ==========================================
# Predictions
# ==========================================
y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========\n")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2) Score: {r2:.4f}")

# ==========================================
# Graph 3: Actual vs Predicted
# ==========================================
plt.figure(figsize=(6,6))

plt.scatter(
    y_test,
    y_pred,
    color="blue"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.tight_layout()
plt.savefig("images/actual_vs_predicted.png", dpi=300)
plt.close()

# ==========================================
# Prediction Function
# ==========================================
def predict_car_price(
    present_price,
    driven_kms,
    fuel_type,
    selling_type,
    transmission,
    owner,
    car_age
):

    input_data = pd.DataFrame([{
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Fuel_Type": fuel_type,
        "Selling_type": selling_type,
        "Transmission": transmission,
        "Owner": owner,
        "Car_Age": car_age
    }])

    prediction = pipeline.predict(input_data)

    return prediction[0]

# ==========================================
# Sample Prediction
# ==========================================
sample_price = predict_car_price(
    present_price=9.54,
    driven_kms=43000,
    fuel_type="Diesel",
    selling_type="Dealer",
    transmission="Manual",
    owner=0,
    car_age=13
)

print(f"\nSample Prediction for Input Car: {sample_price:.2f} Lakhs")

# ==========================================
# Graph 4: Feature Importance
# ==========================================
feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

importance = pipeline.named_steps["regressor"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature",
    color="steelblue"
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=300)
plt.close()

joblib.dump(pipeline, "models/car_price_model.pkl")

print("\nModel saved successfully!")
print("Location: models/car_price_model.pkl")