from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

# Import helper functions from predictive_analysis
from predictive_analysis import find_target, choose_features, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "spacex_clean.csv"

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Clean dataset not found: {DATA_FILE}")

# Load dataset and filter known binary target
df = pd.read_csv(DATA_FILE)

target = find_target(df)
features = choose_features(df, target)

# Keep only rows with known target 0/1
df = df[features + [target]].copy()
df = df.dropna(subset=[target])

y = pd.to_numeric(df[target], errors="coerce")
mask = y.isin([0, 1])
df = df.loc[mask].copy()
y = y.loc[mask].astype(int)
X = df[features].copy()

# Use only rows with known target
print(f"Using {len(df)} observations for cross-validation (target known).")
print("Target distribution:")
print(y.value_counts().sort_index())

models = {
    "Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

for name, estimator in models.items():
    fold_metrics = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "balanced_accuracy": [],
        "roc_auc": [],
        "confusion_matrices": [],
    }

    fold_idx = 0
    for train_idx, test_idx in cv.split(X, y):
        fold_idx += 1
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        preprocessor = build_preprocessor(X_train)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        bal = balanced_accuracy_score(y_test, y_pred)

        # ROC-AUC when both classes present in test fold
        roc = None
        if y_test.nunique() == 2:
            try:
                if hasattr(pipeline, "predict_proba"):
                    y_score = pipeline.predict_proba(X_test)[:, 1]
                    roc = roc_auc_score(y_test, y_score)
                elif hasattr(pipeline, "decision_function"):
                    y_score = pipeline.decision_function(X_test)
                    roc = roc_auc_score(y_test, y_score)
            except Exception:
                roc = None

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        fold_metrics["accuracy"].append(acc)
        fold_metrics["precision"].append(prec)
        fold_metrics["recall"].append(rec)
        fold_metrics["f1"].append(f1)
        fold_metrics["balanced_accuracy"].append(bal)
        fold_metrics["roc_auc"].append(roc)
        fold_metrics["confusion_matrices"].append(cm)

    results[name] = fold_metrics

# Print per-fold scores and aggregate
print("\nCross-validation results (5 folds):\n")
summary = []
for name, metrics in results.items():
    print(f"Model: {name}")
    for i in range(len(metrics["accuracy"])):
        print(
            f" Fold {i+1}: Accuracy={metrics['accuracy'][i]:.4f}, Precision={metrics['precision'][i]:.4f}, "
            f"Recall={metrics['recall'][i]:.4f}, F1={metrics['f1'][i]:.4f}, BalancedAcc={metrics['balanced_accuracy'][i]:.4f}, ROC-AUC={metrics['roc_auc'][i] if metrics['roc_auc'][i] is not None else 'NA'}"
        )
    # compute means and stds, taking care with ROC-AUC None values
    def mean_std(arr):
        a = np.array(arr, dtype=float)
        return np.nanmean(a), np.nanstd(a, ddof=0)

    acc_mean, acc_std = mean_std(metrics["accuracy"])
    prec_mean, prec_std = mean_std(metrics["precision"])
    rec_mean, rec_std = mean_std(metrics["recall"])
    f1_mean, f1_std = mean_std(metrics["f1"])
    bal_mean, bal_std = mean_std(metrics["balanced_accuracy"])
    roc_vals = [r for r in metrics["roc_auc"] if r is not None]
    if roc_vals:
        roc_mean, roc_std = float(np.mean(roc_vals)), float(np.std(roc_vals, ddof=0))
    else:
        roc_mean, roc_std = (np.nan, np.nan)

    summary.append(
        (
            name,
            (acc_mean, acc_std),
            (prec_mean, prec_std),
            (rec_mean, rec_std),
            (f1_mean, f1_std),
            (bal_mean, bal_std),
            (roc_mean, roc_std),
        )
    )

    print(
        f" Summary: Accuracy {acc_mean:.4f} ± {acc_std:.4f}, Precision {prec_mean:.4f} ± {prec_std:.4f}, "
        f"Recall {rec_mean:.4f} ± {rec_std:.4f}, F1 {f1_mean:.4f} ± {f1_std:.4f}, BalancedAcc {bal_mean:.4f} ± {bal_std:.4f}, ROC-AUC {roc_mean if not np.isnan(roc_mean) else 'NA'} ± {roc_std if not np.isnan(roc_std) else 'NA'}"
    )
    print()

# Determine best model by mean F1, then mean balanced accuracy, then mean accuracy
summary_sorted = sorted(
    summary,
    key=lambda x: (x[4][0], x[5][0], x[1][0]),
    reverse=True,
)

best = summary_sorted[0]

# Check for ties within a tiny epsilon
eps = 1e-6
candidates = [s for s in summary_sorted if abs(s[4][0] - best[4][0]) <= eps and abs(s[5][0] - best[5][0]) <= eps and abs(s[1][0] - best[1][0]) <= eps]

print("Final ranking (by mean F1, then mean BalancedAcc, then mean Accuracy):")
for idx, s in enumerate(summary_sorted, 1):
    name = s[0]
    print(f" {idx}. {name} — F1 {s[4][0]:.4f} ± {s[4][1]:.4f}, BalancedAcc {s[5][0]:.4f} ± {s[5][1]:.4f}, Accuracy {s[1][0]:.4f} ± {s[1][1]:.4f}")

if len(candidates) > 1:
    tied_names = ", ".join([c[0] for c in candidates])
    print(f"\nNOTE: Multiple models are essentially tied: {tied_names}")

print(f"\nSelected best model: {best[0]} (mean F1 {best[4][0]:.4f})")

# Compare to previous train/test split results
print("\nComparison note: previous single train/test split showed high Accuracy/F1, but that split had very few negative class examples in the test set (only 1), so CV results provide a more robust estimate.")

# End
