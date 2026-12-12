
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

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

class_weight_options = {
    "Original RF": None,
    "Balanced RF": "balanced",
    "Balanced Subsample RF": "balanced_subsample"
}

results = []

for name, weight in class_weight_options.items():

    print(f"\nTraining {name}...")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight=weight
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Macro F1": round(macro_f1 * 100, 2)
    })

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1 * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=encoder.classes_,
        zero_division=0
    ))

results_df = pd.DataFrame(results)

print("\nFINAL CLASS WEIGHT COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "class_weight_comparison.csv",
    index=False
)

print("\nResults saved to class_weight_comparison.csv")
