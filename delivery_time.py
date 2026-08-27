# ============================================
# DELIVERY TIME PREDICTION - ML PROJECT
# ============================================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn as sk

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================
# 2. LOAD DATASET
# ============================================

df = pd.read_csv("08_delivery_time.csv")
df = pd.read_csv("08_delivery_time.csv")

print("\n========== TRAFFIC LEVELS ==========")
print(df["traffic_level"].value_counts(dropna=False))



print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns)

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))


# ============================================
# 3. CHECK MISSING VALUES
# ============================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# ============================================
# 4. CHECK DUPLICATE ROWS
# ============================================

print("\n========== DUPLICATES ==========")
print("Number of duplicate rows:", df.duplicated().sum())


# ============================================
# 5. REMOVE DUPLICATES
# ============================================

df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)


# ============================================
# 6. CHECK INVALID VALUES
# ============================================

print("\n========== INVALID VALUES ==========")

print("Negative distance:")
print(df[df["distance_km"] < 0])

print("\nNegative items:")
print(df[df["items"] < 0])

print("\nNegative preparation time:")
print(df[df["preparation_minutes"] < 0])

print("\nNegative delivery time:")
print(df[df["delivery_minutes"] < 0])

print("\nTraffic levels:")
print(df["traffic_level"].value_counts(dropna=False))


# ============================================
# 7. CLEAN DATA
# ============================================

# Convert numerical columns to numeric
numeric_columns = [
    "distance_km",
    "items",
    "preparation_minutes",
    "delivery_minutes"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# Replace invalid negative values with NaN
for column in numeric_columns:
    df.loc[df[column] < 0, column] = np.nan


# Clean traffic values
df["traffic_level"] = df["traffic_level"].astype(str).str.strip().str.lower()

valid_traffic = ["low", "medium", "high"]

df.loc[
    ~df["traffic_level"].isin(valid_traffic),
    "traffic_level"
] = np.nan


# Fill missing numerical values with median
for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())


# Fill missing traffic values safely
traffic_mode = df["traffic_level"].mode()

if not traffic_mode.empty:
    df["traffic_level"] = df["traffic_level"].fillna(traffic_mode[0])
else:
    df["traffic_level"] = df["traffic_level"].fillna("medium")
    




print("\n========== DATA AFTER CLEANING ==========")
print(df.isnull().sum())

# CHECK DELIVERY TIME OUTLIERS
plt.figure(figsize=(8, 5))
sns.boxplot(y=df["delivery_minutes"])
plt.title("Delivery Time Outliers")
plt.ylabel("Delivery Time (minutes)")
plt.show()
# ============================================
# DISTANCE VS DELIVERY TIME
# ============================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="distance_km",
    y="delivery_minutes"
)

plt.title("Distance vs Delivery Time")
plt.xlabel("Distance (km)")
plt.ylabel("Delivery Time (minutes)")

plt.show()
# ============================================
# TRAFFIC LEVEL VS DELIVERY TIME
# ============================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="traffic_level",
    y="delivery_minutes"
)

plt.title("Traffic Level vs Delivery Time")
plt.xlabel("Traffic Level")
plt.ylabel("Delivery Time (minutes)")

plt.show()
# ============================================
# PREPARE DATA FOR MACHINE LEARNING
# ============================================

X = df[
    [
        "distance_km",
        "items",
        "traffic_level",
        "preparation_minutes"
    ]
]

y = df["delivery_minutes"]

print("\n========== FEATURES (X) ==========")
print(X.head())

print("\n========== TARGET (y) ==========")
print(y.head())

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
# ============================================
# SPLIT DATA INTO TRAINING AND TESTING
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== TRAINING & TESTING DATA ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)
# ============================================
# ENCODE TRAFFIC LEVEL
# ============================================

categorical_features = ["traffic_level"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "traffic",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

print("\nTraffic level encoding prepared!")
# ============================================
# CREATE RANDOM FOREST MODEL
# ============================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)

print("\nRandom Forest model created!")

# ============================================
# 8. OUTLIER CHECK
# ============================================

plt.figure(figsize=(8, 5))

sns.boxplot(y=df["delivery_minutes"])

plt.title("Delivery Time Outliers")
plt.ylabel("Delivery Time (minutes)")

plt.show()


# ============================================
# 9. HISTOGRAMS
# ============================================

df[numeric_columns].hist(
    figsize=(12, 8),
    bins=20
)

plt.suptitle("Distribution of Numerical Features")

plt.tight_layout()
plt.show()


# ============================================
# 10. DISTANCE VS DELIVERY TIME
# ============================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="distance_km",
    y="delivery_minutes"
)

plt.title("Distance vs Delivery Time")
plt.xlabel("Distance (km)")
plt.ylabel("Delivery Time (minutes)")

plt.show()


# ============================================
# 11. TRAFFIC VS DELIVERY TIME
# ============================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="traffic_level",
    y="delivery_minutes"
)

plt.title("Traffic Level vs Delivery Time")
plt.xlabel("Traffic Level")
plt.ylabel("Delivery Time (minutes)")

plt.show()


# ============================================
# 12. ITEMS VS DELIVERY TIME
# ============================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="items",
    y="delivery_minutes"
)

plt.title("Number of Items vs Delivery Time")
plt.xlabel("Number of Items")
plt.ylabel("Delivery Time (minutes)")

plt.show()


# ============================================
# 13. CORRELATION HEATMAP
# ============================================

correlation = df[numeric_columns].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()


# ============================================
# 14. FEATURE ENGINEERING
# ============================================

# Create distance per item

df["distance_per_item"] = (
    df["distance_km"] /
    df["items"].replace(0, np.nan)
)

df["distance_per_item"] = df["distance_per_item"].fillna(
    df["distance_per_item"].median()
)


# Additional useful feature

df["total_preparation_distance"] = (
    df["preparation_minutes"] +
    df["distance_km"]
)


print("\n========== NEW FEATURES ==========")
print(df.head())


# ============================================
# 15. DEFINE FEATURES AND TARGET
# ============================================

X = df[
    [
        "distance_km",
        "items",
        "traffic_level",
        "preparation_minutes",
        "distance_per_item",
        "total_preparation_distance"
    ]
]

y = df["delivery_minutes"]


print("\n========== X ==========")
print(X.head())

print("\n========== y ==========")
print(y.head())


# ============================================
# 16. TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# ============================================
# 17. ENCODE TRAFFIC LEVEL
# ============================================

categorical_features = ["traffic_level"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "traffic",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================
# 18. CREATE ML MODEL
# ============================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)


# ============================================
# 19. TRAIN MODEL
# ============================================

print("\n========== TRAINING MODEL ==========")

model.fit(X_train, y_train)

print("Model training completed!")
# ============================================
# MAKE PREDICTIONS
# ============================================

y_pred = model.predict(X_test)

print("\n========== PREDICTIONS ==========")
print(y_pred[:10])

# ============================================
# 20. MAKE PREDICTIONS
# ============================================

y_pred = model.predict(X_test)


# ============================================
# 21. MODEL EVALUATION
# ============================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)


print("\n========== MODEL PERFORMANCE ==========")

print("Mean Absolute Error:", round(mae, 2))

print("Root Mean Squared Error:", round(rmse, 2))

print("R² Score:", round(r2, 2))


# ============================================
# 22. ACTUAL VS PREDICTED
# ============================================

comparison = pd.DataFrame({
    "Actual Delivery Time": y_test.values,
    "Predicted Delivery Time": y_pred
})

print("\n========== ACTUAL VS PREDICTED ==========")
print(comparison.head(10))


# ============================================
# 23. ACTUAL VS PREDICTED GRAPH
# ============================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")

plt.title("Actual vs Predicted Delivery Time")

# Perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.show()


# ============================================
# 24. PREDICT DELIVERY TIME FOR NEW ORDER
# ============================================

new_order = pd.DataFrame({
    "distance_km": [8],
    "items": [3],
    "traffic_level": ["high"],
    "preparation_minutes": [15]
})

new_order["distance_per_item"] = (
    new_order["distance_km"] /
    new_order["items"]
)

new_order["total_preparation_distance"] = (
    new_order["preparation_minutes"] +
    new_order["distance_km"]
)


prediction = model.predict(new_order)

print("\n========== NEW DELIVERY PREDICTION ==========")

print(
    "Estimated delivery time:",
    round(prediction[0], 2),
    "minutes"
)


# ============================================
# PROJECT COMPLETED
# ============================================

print("\n======================================")
print(" DELIVERY TIME ML PROJECT COMPLETED!")
print("======================================")
import joblib

# Save the trained delivery time prediction model
joblib.dump(model, "delivery_time_model.pkl")

print("Delivery time model saved successfully!")
# Load the saved model
loaded_model = joblib.load("delivery_time_model.pkl")

print("\nModel loaded successfully!")