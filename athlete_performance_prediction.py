import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


print("=" * 80)
print("          ATHLETE PERFORMANCE PREDICTION MODEL")
print("=" * 80)


# ------------------------------------------
# Load Data
# ------------------------------------------

data = pd.read_csv(
    "athlete_performance_prediction_data.csv"
)

data["Date"] = pd.to_datetime(
    data["Date"]
)

data = data.sort_values(
    ["Athlete", "Date"]
).reset_index(drop=True)


# ------------------------------------------
# Data Validation
# ------------------------------------------

print("\n" + "=" * 80)
print("DATA VALIDATION")
print("=" * 80)

print(f"Rows           : {len(data)}")
print(f"Columns        : {len(data.columns)}")
print(
    f"Missing values : "
    f"{data.isnull().sum().sum()}"
)


# ------------------------------------------
# Create Previous Performance
# ------------------------------------------

data["Previous_Performance"] = (
    data.groupby("Athlete")["Performance_Score"]
    .shift(1)
)


# ------------------------------------------
# Create Training Load Trend
# ------------------------------------------

data["Previous_Load"] = (
    data.groupby("Athlete")["Training_Load"]
    .shift(1)
)


data["Load_Change"] = (
    data["Training_Load"]
    -
    data["Previous_Load"]
)


# ------------------------------------------
# Prepare Modeling Dataset
# ------------------------------------------

model_data = data.dropna(
    subset=[
        "Previous_Performance",
        "Previous_Load"
    ]
).copy()


features = [
    "Training_Load",
    "Sleep_Quality",
    "Wellness_Score",
    "Readiness_Score",
    "Previous_Performance",
    "Previous_Load",
    "Load_Change"
]


target = "Performance_Score"


# ------------------------------------------
# Chronological Train/Test Split
# ------------------------------------------

train_parts = []
test_parts = []

for athlete in model_data["Athlete"].unique():

    athlete_data = model_data[
        model_data["Athlete"] == athlete
    ].copy()

    athlete_data = athlete_data.sort_values(
        "Date"
    )

    split_index = int(
        len(athlete_data) * 0.75
    )

    train_parts.append(
        athlete_data.iloc[:split_index]
    )

    test_parts.append(
        athlete_data.iloc[split_index:]
    )


train = pd.concat(
    train_parts
).reset_index(drop=True)

test = pd.concat(
    test_parts
).reset_index(drop=True)


print("\n" + "=" * 80)
print("MODEL DATASET")
print("=" * 80)

print(f"Training observations : {len(train)}")
print(f"Testing observations  : {len(test)}")


# ------------------------------------------
# Create X and y
# ------------------------------------------

X_train = train[features]

y_train = train[target]

X_test = test[features]

y_test = test[target]


# ------------------------------------------
# Train Random Forest Model
# ------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=2,
    random_state=42
)


model.fit(
    X_train,
    y_train
)


# ------------------------------------------
# Predictions
# ------------------------------------------

predictions = model.predict(
    X_test
)


# ------------------------------------------
# Model Evaluation
# ------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


print("\n" + "=" * 80)
print("MODEL PERFORMANCE")
print("=" * 80)

print(
    f"MAE  : {mae:.2f}"
)

print(
    f"RMSE : {rmse:.2f}"
)

print(
    f"R²   : {r2:.3f}"
)


# ------------------------------------------
# Prediction Results
# ------------------------------------------

results = test[
    [
        "Athlete",
        "Date",
        "Performance_Score",
        "Training_Load",
        "Readiness_Score"
    ]
].copy()


results["Predicted_Performance"] = (
    predictions
)

results["Prediction_Error"] = (
    results["Performance_Score"]
    -
    results["Predicted_Performance"]
)


results["Absolute_Error"] = (
    results["Prediction_Error"]
    .abs()
)


print("\n" + "=" * 80)
print("PREDICTION RESULTS")
print("=" * 80)

display_results = results.copy()

display_results[
    "Predicted_Performance"
] = display_results[
    "Predicted_Performance"
].round(2)

display_results[
    "Prediction_Error"
] = display_results[
    "Prediction_Error"
].round(2)

display_results[
    "Absolute_Error"
] = display_results[
    "Absolute_Error"
].round(2)


print(
    display_results.to_string(
        index=False
    )
)


# ------------------------------------------
# Feature Importance
# ------------------------------------------

importance = pd.DataFrame(
    {
        "Feature": features,
        "Importance": model.feature_importances_
    }
)

importance = importance.sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)


print("\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

print(
    importance.to_string(
        index=False,
        formatters={
            "Importance": "{:.3f}".format
        }
    )
)


# ------------------------------------------
# Feature Importance Plot
# ------------------------------------------

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.gca().invert_yaxis()

plt.title(
    "Feature Importance for Performance Prediction"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.tight_layout()

plt.savefig(
    "feature_importance.png",
    dpi=300
)

plt.show()


# ------------------------------------------
# Actual vs Predicted
# ------------------------------------------

plt.figure(
    figsize=(8, 6)
)

plt.scatter(
    y_test,
    predictions
)

minimum = min(
    y_test.min(),
    predictions.min()
)

maximum = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(
    "Actual vs Predicted Performance"
)

plt.xlabel(
    "Actual Performance Score"
)

plt.ylabel(
    "Predicted Performance Score"
)

plt.tight_layout()

plt.savefig(
    "actual_vs_predicted.png",
    dpi=300
)

plt.show()


# ------------------------------------------
# Export Results
# ------------------------------------------

results.to_csv(
    "performance_predictions.csv",
    index=False
)

importance.to_csv(
    "feature_importance.csv",
    index=False
)


# ------------------------------------------
# Final Output
# ------------------------------------------

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print("Generated files:")

print("1. performance_predictions.csv")
print("2. feature_importance.csv")
print("3. feature_importance.png")
print("4. actual_vs_predicted.png")

print("\n" + "=" * 80)
print("MONITOR • MODEL • PREDICT • EVALUATE")
print("=" * 80)