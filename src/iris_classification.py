"""
CodeAlpha Data Science Internship - Task 1
Iris Flower Classification

Trains and compares several machine learning classifiers that predict the
species of an Iris flower (setosa, versicolor, virginica) from its sepal and
petal measurements, then evaluates the best model on unseen test data.

Run from the project root:
    python src/iris_classification.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # works without a display (servers / CI)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, IMG_DIR, MODEL_DIR = ROOT / "data", ROOT / "images", ROOT / "models"
for folder in (DATA_DIR, IMG_DIR, MODEL_DIR):
    folder.mkdir(exist_ok=True)

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load the Iris dataset via scikit-learn and save a CSV copy."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = FEATURES + ["species_id"]
    df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))
    df.to_csv(DATA_DIR / "iris.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# 2. Exploratory data analysis
# ----------------------------------------------------------------------------
def explore(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape}")
    print(f"\nMissing values:\n{df.isna().sum().to_string()}")
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print(f"\nClass distribution:\n{df['species'].value_counts().to_string()}")
    print(f"\nSummary statistics:\n{df[FEATURES].describe().round(2).to_string()}")

    # Pair plot
    sns.pairplot(df, vars=FEATURES, hue="species", palette="Set2",
                 diag_kind="hist")
    plt.suptitle("Iris Pair Plot", y=1.02)
    plt.savefig(IMG_DIR / "pairplot.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Box plots
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, FEATURES):
        sns.boxplot(data=df, x="species", y=col, hue="species",
                    palette="Set2", legend=False, ax=ax)
        ax.set_title(col.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(IMG_DIR / "boxplots.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 3. Model building and comparison
# ----------------------------------------------------------------------------
def get_models() -> dict:
    """Candidate classifiers. Scale-sensitive models get a StandardScaler."""
    def scaled(clf):
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    return {
        "Logistic Regression": scaled(LogisticRegression(max_iter=500)),
        "K-Nearest Neighbors": scaled(KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": scaled(SVC(kernel="rbf", random_state=RANDOM_STATE)),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200,
                                                random_state=RANDOM_STATE),
    }


def main() -> None:
    df = load_data()
    explore(df)

    X, y = df[FEATURES], df["species"]

    # 80/20 stratified split keeps class proportions equal in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    # 5-fold stratified cross-validation on the TRAINING set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (5-fold cross-validation on training data)")
    print("=" * 70)
    for name, model in get_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv)
        results.append({"Model": name, "CV Mean Accuracy": scores.mean(),
                        "CV Std": scores.std()})
        print(f"{name:<22} {scores.mean():.4f} (+/- {scores.std():.4f})")

    results_df = pd.DataFrame(results).sort_values("CV Mean Accuracy",
                                                   ascending=False)
    results_df.round(4).to_csv(ROOT / "model_comparison.csv", index=False)

    plt.figure(figsize=(8, 4))
    sns.barplot(data=results_df, x="CV Mean Accuracy", y="Model",
                hue="Model", palette="viridis", legend=False)
    plt.xlim(0.8, 1.0)
    plt.title("Cross-Validation Accuracy by Model")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # 4. Final evaluation on the held-out test set
    # ------------------------------------------------------------------
    best_name = results_df.iloc[0]["Model"]
    best_model = get_models()[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    print("\n" + "=" * 70)
    print(f"FINAL EVALUATION - {best_name} (unseen test data)")
    print("=" * 70)
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred))

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion matrix:\n", cm)

    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # Feature importance (tree-based models only)
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_,
                        index=FEATURES).sort_values()
        imp.plot.barh(color="teal", figsize=(6, 4),
                      title="Feature Importance")
        plt.tight_layout()
        plt.savefig(IMG_DIR / "feature_importance.png", dpi=150)
        plt.close()

    # ------------------------------------------------------------------
    # 5. Save model + demo prediction
    # ------------------------------------------------------------------
    joblib.dump(best_model, MODEL_DIR / "iris_model.joblib")
    print(f"\nModel saved to: {MODEL_DIR / 'iris_model.joblib'}")

    sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=FEATURES)
    print(f"Demo prediction for {sample.values.tolist()[0]} -> "
          f"{best_model.predict(sample)[0]}")


if __name__ == "__main__":
    main()
