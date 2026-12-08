import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from bcpipeline import BinaryClassifier


def test_saved_demo_model_and_metadata():
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "breast_cancer.joblib"
    metrics_path = root / "models" / "breast_cancer_metrics.json"

    assert model_path.is_file()
    assert metrics_path.is_file()

    model = BinaryClassifier.load(model_path)
    X = load_breast_cancer(as_frame=True).frame.drop(columns="target").iloc[:3]
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    assert predictions.shape == (3,)
    assert probabilities.shape == (3, 2)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["best_model"] in metrics["cv_results"]
    assert metrics["rows"] == 569
