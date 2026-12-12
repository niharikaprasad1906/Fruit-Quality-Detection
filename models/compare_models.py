
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, f1_score


# Load both datasets
original_df = pd.read_csv("fruit_features.csv")
segmented_df = pd.read_csv("fruit_features_segmented.csv")


# Features used for training
feature_columns = [
    "mean_hue",
    "mean_saturation",
    "mean_brightness",
    "contrast",
    "homogeneity",
    "energy",
    "correlation"
]

# Match corresponding images in both datasets
keys = ["filename", "fruit", "quality"]

original_df = original_df.sort_values(keys).reset_index(drop=True)
segmented_df = segmented_df.sort_values(keys).reset_index(drop=True)

paired_df = pd.merge(
    original_df,
    segmented_df,
    on=keys,
    suffixes=("_original", "_segmented"),
    validate="one_to_one"
)

if len(paired_df) != 3200:
    raise ValueError(
        f"Expected 3200 matched images, found {len(paired_df)}"
    )

print("Matched images:", len(paired_df))


# Create target classes
y = paired_df["fruit"] + "_" + paired_df["quality"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)


# Generate one common train-test split
indices = np.arange(len(paired_df))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


# Define models
def create_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf")
        ),

        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        )
    }


# Evaluate both datasets
all_results = []

datasets = {
    "Original Images": [
        col + "_original" for col in feature_columns
    ],

    "Segmented Images": [
        col + "_segmented" for col in feature_columns
    ]
}


for dataset_name, columns in datasets.items():

    print("\n================================")
    print("DATASET:", dataset_name)
    print("================================")

    X = paired_df[columns]

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y_encoded[train_indices]
    y_test = y_encoded[test_indices]

    models = create_models()

    for model_name, model in models.items():

        print("\nTraining", model_name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        all_results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Macro F1 (%)": round(macro_f1 * 100, 2)
        })


# Display final comparison
results_df = pd.DataFrame(all_results)

print("\n\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "model_comparison_results.csv",
    index=False
)

print("\nResults saved to model_comparison_results.csv")
