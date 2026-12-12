
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

df = pd.read_csv("fruit_features_segmented.csv")

df = df.sort_values(
    by=["filename", "fruit", "quality"]
).reset_index(drop=True)

feature_columns = [
    "mean_hue",
    "mean_saturation",
    "mean_brightness",
    "contrast",
    "homogeneity",
    "energy",
    "correlation"
]

X = df[feature_columns]
y = df["fruit"] + "_" + df["quality"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Hyperparameter combinations to test
parameter_grid = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.8]
}

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=parameter_grid,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=2
)

print("Starting Random Forest hyperparameter tuning...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print("\nBEST PARAMETERS")
print(grid_search.best_params_)

print("\nTUNED MODEL RESULTS")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {f1 * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_
))

# Save results
results = pd.DataFrame(grid_search.cv_results_)
results.to_csv("random_forest_tuning_results.csv", index=False)

import joblib
joblib.dump(best_model, "best_segmented_random_forest.pkl")

print("\nSaved tuning results and best model.")
