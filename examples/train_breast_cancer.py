"""Train and export a binary classifier with the built-in breast cancer dataset."""

import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from bcpipeline import BinaryClassifier


def main():
    dataset = load_breast_cancer(as_frame=True)
    X = pd.DataFrame(dataset.data)
    y = pd.Series(dataset.target, name="target")

    classifier = BinaryClassifier(random_state=42, cv=5, n_jobs=-1)
    cv_results = classifier.fit(X, y, test_size=0.2)
    evaluation = classifier.evaluate()
    feature_importance = classifier.feature_importance(n_repeats=10)

    output_dir = Path(__file__).resolve().parents[1] / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(output_dir / "breast_cancer.joblib")
    pd.Series(feature_importance, name="permutation_importance").to_csv(
        output_dir / "breast_cancer_feature_importance.csv",
        header=True,
    )

    metrics = {
        "dataset": "sklearn.datasets.load_breast_cancer",
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "classes": {
            str(value): int(count)
            for value, count in y.value_counts().sort_index().items()
        },
        "cv": classifier.cv,
        "cv_results": {
            name: {"mean": float(mean), "std": float(std)}
            for name, (mean, std) in cv_results.items()
        },
        "best_model": evaluation["model"],
        "accuracy": float(evaluation["accuracy"]),
        "f1_macro": float(evaluation["f1_macro"]),
        "decision_threshold": float(classifier.decision_threshold_),
    }
    (output_dir / "breast_cancer_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
