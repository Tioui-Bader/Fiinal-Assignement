from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"

FIGURES_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DATA_FILE = DATA_DIR / "spacex_clean.csv"


# ============================================================
# TARGET
# ============================================================

def find_target(df):
    """Find the Falcon 9 first-stage landing-success target."""

    possible_targets = [
        "landing_success",
        "Class",
        "class",
        "LandingSuccess",
        "landing_outcome",
    ]

    for column in possible_targets:
        if column in df.columns:
            return column

    raise ValueError(
        "\nNo landing-success target was found.\n"
        "Expected one of:\n"
        "landing_success, Class, class, LandingSuccess, landing_outcome\n\n"
        "Do NOT use the API 'success' column because it represents "
        "launch success, not first-stage landing success."
    )


# ============================================================
# FEATURES
# ============================================================

def choose_features(df, target):
    """Choose predictors available in the cleaned dataset."""

    preferred_features = [
        "flight_number",
        "payload_mass",
        "payload_count",
        "year",
        "month",
        "launch_site",
        "orbit",
    ]

    features = [
        column
        for column in preferred_features
        if column in df.columns and column != target
    ]

    if not features:
        raise ValueError(
            "No usable predictor columns were found in spacex_clean.csv."
        )

    return features


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(X):
    """Build preprocessing for numeric and categorical variables."""

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y_true, y_pred, model_name, filename):
    """Save a confusion-matrix image."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Unsuccessful",
            "Successful",
        ],
    )

    display.plot(
        ax=ax,
        values_format="d",
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(
        f"Confusion Matrix - {model_name}",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    return cm


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SPACEX FALCON 9 PREDICTIVE ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_FILE}\n\n"
            "Run the data preparation process first."
        )

    df = pd.read_csv(DATA_FILE)

    print("\nDataset loaded successfully.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    # --------------------------------------------------------
    # Target and features
    # --------------------------------------------------------

    target = find_target(df)
    features = choose_features(df, target)

    print(f"\nTarget: {target}")
    print("\nFeatures:")
    for feature in features:
        print(f"  - {feature}")

    # --------------------------------------------------------
    # Prepare data
    # --------------------------------------------------------

    model_df = df[features + [target]].copy()

    model_df = model_df.dropna(
        subset=[target]
    )

    y = pd.to_numeric(
        model_df[target],
        errors="coerce",
    )

    valid_target = y.isin([0, 1])

    model_df = model_df.loc[
        valid_target
    ].copy()

    y = y.loc[
        valid_target
    ].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "The target must contain both classes 0 and 1."
        )

    X = model_df[features].copy()

    print(f"\nObservations used: {len(model_df)}")

    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    # --------------------------------------------------------
    # Train / test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Print train/test distributions and warn when minority class is very small
    print("\nTrain/Test distribution:")
    print("y_train:")
    print(y_train.value_counts().sort_index())
    print("y_test:")
    print(y_test.value_counts().sort_index())

    # Warn when any class in test set has very few examples
    small_counts = y_test.value_counts()
    for cls, cnt in small_counts.items():
        if cnt <= 1:
            print(
                f"WARNING: class {cls} has only {cnt} sample(s) in the test set — metrics will be unstable."
            )
        elif cnt <= 5:
            print(
                f"NOTICE: class {cls} has only {cnt} samples in the test set — interpret metrics with caution."
            )

    # --------------------------------------------------------
    # Four models
    # --------------------------------------------------------

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=42,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42,
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        ),
    }

    results = []
    fitted_models = {}

    # --------------------------------------------------------
    # Train and evaluate
    # --------------------------------------------------------

    for model_name, estimator in models.items():

        print("\n" + "=" * 70)
        print(model_name)
        print("=" * 70)

        preprocessor = build_preprocessor(X_train)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        predictions = pipeline.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
        )

        # Balanced accuracy (handles imbalanced datasets better)
        balanced_acc = balanced_accuracy_score(y_test, predictions)

        # ROC-AUC when possible and when both classes present in y_test
        roc_auc = None
        try:
            if y_test.nunique() == 2:
                if hasattr(pipeline, "predict_proba"):
                    y_score = pipeline.predict_proba(X_test)[:, 1]
                    roc_auc = roc_auc_score(y_test, y_score)
                elif hasattr(pipeline, "decision_function"):
                    y_score = pipeline.decision_function(X_test)
                    roc_auc = roc_auc_score(y_test, y_score)
        except Exception:
            roc_auc = None

        cm = save_confusion_matrix(
            y_test,
            predictions,
            model_name,
            model_name.lower().replace(" ", "_")
            + "_confusion_matrix.png",
        )

        fitted_models[model_name] = pipeline

        results.append(
            {
                "model": model_name,
                "accuracy": accuracy,
                "balanced_accuracy": balanced_acc,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc": roc_auc,
                "true_negative": int(cm[0, 0]),
                "false_positive": int(cm[0, 1]),
                "false_negative": int(cm[1, 0]),
                "true_positive": int(cm[1, 1]),
            }
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=[
                    "Unsuccessful",
                    "Successful",
                ],
                zero_division=0,
            )
        )

    # --------------------------------------------------------
    # Compare models
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["f1_score", "accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    # Convert pandas value to normal Python string.
    # This prevents the Pylance error shown in your screenshot.

    best_name = str(
        results_df.loc[0, "model"]
    )

    best_model = fitted_models[
        best_name
    ]

    best_predictions = best_model.predict(
        X_test
    )

    best_cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=[0, 1],
    )

    best_row = results_df.iloc[0]

    # --------------------------------------------------------
    # Save comparison table
    # --------------------------------------------------------

    comparison_file = (
        DATA_DIR / "model_comparison.csv"
    )

    results_df.to_csv(
        comparison_file,
        index=False,
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    best_model_file = (
        MODELS_DIR / "best_model.joblib"
    )

    joblib.dump(
        best_model,
        best_model_file,
    )

    # --------------------------------------------------------
    # Save best confusion matrix
    # --------------------------------------------------------

    save_confusion_matrix(
        y_test,
        best_predictions,
        str(best_name) + " (Best Model)",
        "best_model_confusion_matrix.png",
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary_file = (
        DATA_DIR / "best_model_summary.txt"
    )

    summary = f"""
============================================================
SPACEX FALCON 9 PREDICTIVE ANALYSIS
============================================================

Target:
{target}

Features:
{", ".join(features)}

Observations:
{len(model_df)}

Training observations:
{len(X_train)}

Testing observations:
{len(X_test)}


============================================================
MODEL COMPARISON
============================================================

{results_df.to_string(index=False)}


============================================================
BEST MODEL
============================================================

Model:
{best_name}

Accuracy:
{best_row["accuracy"]:.4f}

Precision:
{best_row["precision"]:.4f}

Recall:
{best_row["recall"]:.4f}

F1-score:
{best_row["f1_score"]:.4f}


============================================================
BEST MODEL CONFUSION MATRIX
============================================================

                 Predicted
                 0       1

Actual 0         {best_cm[0, 0]}       {best_cm[0, 1]}

Actual 1         {best_cm[1, 0]}       {best_cm[1, 1]}


0 = Unsuccessful landing
1 = Successful landing


============================================================
FILES
============================================================

model_comparison.csv
best_model_summary.txt
best_model.joblib
best_model_confusion_matrix.png
"""

    summary_file.write_text(
        summary,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # FINAL CONSOLE OUTPUT
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\n")
    print("=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(f"Model    : {best_name}")
    print(
        f"Accuracy : {best_row['accuracy']:.4f}"
    )
    print(
        f"Precision: {best_row['precision']:.4f}"
    )
    print(
        f"Recall   : {best_row['recall']:.4f}"
    )
    print(
        f"F1-score : {best_row['f1_score']:.4f}"
    )

    print("\nBest Model Confusion Matrix:")
    print(best_cm)

    print("\nFiles created:")
    print(f"- {comparison_file}")
    print(f"- {summary_file}")
    print(f"- {best_model_file}")
    print(
        f"- {FIGURES_DIR / 'best_model_confusion_matrix.png'}"
    )

    print("\nAnalysis completed successfully!")




if __name__ == "__main__":
    main()