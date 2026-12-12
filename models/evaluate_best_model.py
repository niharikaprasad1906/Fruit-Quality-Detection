
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load segmented dataset
df = pd.read_csv("fruit_features_segmented.csv")

# Maintain the same row order used in model comparison
df = df.sort_values(
    by=["filename", "fruit", "quality"]
).reset_index(drop=True)

# Select features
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

# Create class labels
y = df["fruit"] + "_" + df["quality"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

print("Training Segmented Random Forest...")
model.fit(X_train, y_train)
joblib.dump(
    model,
    "models/best_fruit_quality_model.pkl"
)

print("Best model saved successfully!")
# Feature importance
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    "segmented_feature_importance.csv",
    index=False
)

# Plot feature importance
plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance - Segmented Random Forest")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(
    "segmented_feature_importance.png",
    dpi=300
)

plt.show()

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY")
print(f"{accuracy * 100:.2f}%")

# Classification report
report = classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_,
    zero_division=0
))

report_df.to_csv(
    "segmented_classification_report.csv"
)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=range(len(encoder.classes_))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

fig, ax = plt.subplots(figsize=(16, 14))

display.plot(
    cmap="Blues",
    xticks_rotation=90,
    ax=ax,
    colorbar=False
)

plt.title("Confusion Matrix - Segmented Random Forest")
plt.tight_layout()

plt.savefig(
    "segmented_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFiles saved successfully:")
print("1. segmented_classification_report.csv")
print("2. segmented_confusion_matrix.png")
