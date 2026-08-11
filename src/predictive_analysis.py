import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA / "spacex_clean.csv")

    features = [
        "flight_number",
        "year",
        "month",
        "payload_count",
    ]

    model_df = df[features + ["landing_success"]].dropna()

    X = model_df[features]
    y = model_df["landing_success"]

    # If the current API data contains only one class, ML cannot be trained.
    if y.nunique() < 2:
        print("The current data contains only one target class. "
              "Use the completed IBM capstone dataset for the final ML analysis.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }

    results = []

    for name, estimator in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)

        results.append({"model": name, "accuracy": acc})

        print(f"\n{name}")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred, zero_division=0))

    result_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    result_df.to_csv(DATA / "model_comparison.csv", index=False)

    print("\nModel comparison:")
    print(result_df)

if __name__ == "__main__":
    main()
