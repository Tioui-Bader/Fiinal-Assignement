import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data")
FIGURES_DIR = Path("figures")
MODELS_DIR = Path("models")

FIGURES_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    file_path = DATA_DIR / "spacex_clean.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Please place spacex_clean.csv inside the data/ directory."
        )

    df = pd.read_csv(file_path)

    print("=" * 70)
    print("SPACE X FALCON 9 - PREDICTIVE ANALYSIS")
    print("=" * 70)

    print(f"\nDataset shape: {df.shape}")

    return df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    features = [
        "flight_number",
        "year",
        "month",
        "payload_count"
    ]

    target = "landing_success"

    missing_columns = [
        column
        for column in features + [target]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    model_df = df[features + [target]].dropna()

    X = model_df[features]
    y = model_df[target]

    print("\nFeatures:")
    print(features)

    print("\nTarget:")
    print(target)

    print("\nNumber of observations:", len(model_df))

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    if y.nunique() < 2:
        raise ValueError(
            "The target contains only one class. "
            "At least two classes are required for classification."
        )

    return X, y


# ============================================================
# MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "KNN":
            KNeighborsClassifier(
                n_neighbors=5
            ),

        "SVM":
            SVC(
                kernel="rbf",
                probability=True,
                random_state=42
            )
    }

    return models


# ============================================================
# PIPELINE
# ============================================================

def create_pipeline(model):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            model
        )
    ])


# ============================================================
# STRATIFIED 5-FOLD CROSS-VALIDATION
# ============================================================

def cross_validation_evaluation(X, y, models):

    print("\n")
    print("=" * 70)
    print("STRATIFIED 5-FOLD CROSS-VALIDATION")
    print("=" * 70)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc"
    }

    results = []

    for name, model in models.items():

        print(f"\nEvaluating: {name}")

        pipeline = create_pipeline(model)

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            error_score="raise"
        )

        result = {
            "Model": name,

            "Accuracy Mean":
                scores["test_accuracy"].mean(),

            "Accuracy Std":
                scores["test_accuracy"].std(),

            "Precision Mean":
                scores["test_precision"].mean(),

            "Precision Std":
                scores["test_precision"].std(),

            "Recall Mean":
                scores["test_recall"].mean(),

            "Recall Std":
                scores["test_recall"].std(),

            "F1 Mean":
                scores["test_f1"].mean(),

            "F1 Std":
                scores["test_f1"].std(),

            "Balanced Accuracy Mean":
                scores["test_balanced_accuracy"].mean(),

            "Balanced Accuracy Std":
                scores["test_balanced_accuracy"].std(),

            "ROC-AUC Mean":
                scores["test_roc_auc"].mean(),

            "ROC-AUC Std":
                scores["test_roc_auc"].std()
        }

        results.append(result)

        print(
            f"Accuracy: "
            f"{result['Accuracy Mean'] * 100:.2f}% "
            f"+/- {result['Accuracy Std'] * 100:.2f}%"
        )

        print(
            f"Precision: "
            f"{result['Precision Mean'] * 100:.2f}% "
            f"+/- {result['Precision Std'] * 100:.2f}%"
        )

        print(
            f"Recall: "
            f"{result['Recall Mean'] * 100:.2f}% "
            f"+/- {result['Recall Std'] * 100:.2f}%"
        )

        print(
            f"F1-score: "
            f"{result['F1 Mean'] * 100:.2f}% "
            f"+/- {result['F1 Std'] * 100:.2f}%"
        )

        print(
            f"Balanced Accuracy: "
            f"{result['Balanced Accuracy Mean'] * 100:.2f}% "
            f"+/- {result['Balanced Accuracy Std'] * 100:.2f}%"
        )

        print(
            f"ROC-AUC: "
            f"{result['ROC-AUC Mean'] * 100:.2f}% "
            f"+/- {result['ROC-AUC Std'] * 100:.2f}%"
        )

    results_df = pd.DataFrame(results)

    return results_df


# ============================================================
# SELECT BEST MODEL
# ============================================================

def select_best_model(results_df):

    # F1-score is used as the primary selection metric.
    # Balanced Accuracy is also important because the dataset
    # is highly imbalanced.

    results_sorted = results_df.sort_values(
        by=[
            "F1 Mean",
            "Balanced Accuracy Mean"
        ],
        ascending=False
    )

    best_model = results_sorted.iloc[0]["Model"]

    print("\n")
    print("=" * 70)
    print("MODEL SELECTION")
    print("=" * 70)

    print(f"\nBest model according to the evaluation procedure: {best_model}")

    print("\nImportant:")
    print(
        "Logistic Regression, KNN and SVM may be effectively tied "
        "on accuracy and F1-score."
    )

    return best_model


# ============================================================
# HOLD-OUT TEST EVALUATION
# ============================================================

def holdout_evaluation(X, y, models, best_model_name):

    print("\n")
    print("=" * 70)
    print("HOLD-OUT TEST SET EVALUATION")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = models[best_model_name]

    pipeline = create_pipeline(model)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")
    print(cm)

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix Values:")
    print(f"TN = {tn}")
    print(f"FP = {fp}")
    print(f"FN = {fn}")
    print(f"TP = {tp}")

    # --------------------------------------------------------
    # Classification Report
    # --------------------------------------------------------

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Hold-out metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    # ROC-AUC
    if hasattr(pipeline, "predict_proba"):

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        try:
            roc_auc = roc_auc_score(
                y_test,
                probabilities
            )
        except ValueError:
            roc_auc = np.nan

    else:
        roc_auc = np.nan

    print("\nHold-out Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    confusion_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    confusion_df.to_csv(
        DATA_DIR / "confusion_matrix.csv"
    )

    # Save model
    import joblib

    joblib.dump(
        pipeline,
        MODELS_DIR / "best_model.pkl"
    )

    return cm


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results_df):

    output_file = DATA_DIR / "model_comparison.csv"

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\nModel comparison saved to:")
    print(output_file)

    # Also create a presentation-friendly table

    presentation_df = pd.DataFrame({
        "Model": results_df["Model"],

        "Accuracy":
            results_df["Accuracy Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            ),

        "Precision":
            results_df["Precision Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            ),

        "Recall":
            results_df["Recall Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            ),

        "F1-score":
            results_df["F1 Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            ),

        "Balanced Accuracy":
            results_df["Balanced Accuracy Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            ),

        "ROC-AUC":
            results_df["ROC-AUC Mean"].map(
                lambda x: f"{x * 100:.2f}%"
            )
    })

    presentation_df.to_csv(
        DATA_DIR / "model_comparison_presentation.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # 1. Load data
    df = load_data()

    # 2. Prepare ML dataset
    X, y = prepare_data(df)

    # 3. Create models
    models = create_models()

    # 4. Stratified 5-Fold Cross-Validation
    results_df = cross_validation_evaluation(
        X,
        y,
        models
    )

    # 5. Save results
    save_results(results_df)

    # 6. Select best model
    best_model_name = select_best_model(
        results_df
    )

    # 7. Hold-out evaluation
    holdout_evaluation(
        X,
        y,
        models,
        best_model_name
    )

    print("\n")
    print("=" * 70)
    print("PREDICTIVE ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()