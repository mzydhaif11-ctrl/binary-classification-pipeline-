import numpy as np
import pandas as pd
import pytest

from bcpipeline import BinaryClassificationEngine, BinaryClassifier


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "feature_a": np.linspace(-2.0, 2.0, 40),
            "feature_b": rng.normal(size=40),
        }
    )
    y = pd.Series((X["feature_a"] + X["feature_b"] > 0).astype(int))
    return X, y


def test_fit_predict_evaluate_and_feature_importance(binary_data):
    X, y = binary_data
    classifier = BinaryClassifier(cv=2)
    classifier.fit(X, y)

    predictions = classifier.predict(X.iloc[:5])
    metrics = classifier.evaluate()
    importance = classifier.feature_importance(n_repeats=2)

    assert predictions.shape == (5,)
    assert set(predictions).issubset({0, 1})
    assert metrics["model"] in classifier.cv_results_
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert list(importance.index) == list(X.columns)


def test_grid_search_is_available(binary_data):
    X, y = binary_data
    classifier = BinaryClassifier(cv=2, grid_search=True)
    classifier.fit(X, y)

    assert classifier.grid_results_
    assert classifier.decision_threshold_ >= 0.0
    assert classifier.decision_threshold_ <= 1.0


@pytest.mark.parametrize(
    ("X", "y", "message"),
    [
        (pd.DataFrame({"a": [1, 2]}), pd.Series([0, 0]), "exactly two"),
        (pd.DataFrame({"a": [1, 2]}), pd.Series([0, 1, 0]), "same number"),
        (pd.DataFrame({"a": [1, "bad"], "b": [2, 3]}), pd.Series([0, 1]), "numeric"),
    ],
)
def test_invalid_data(X, y, message):
    with pytest.raises(ValueError, match=message):
        BinaryClassifier(cv=2).fit(X, y)


def test_backward_compatible_engine(binary_data):
    X, y = binary_data
    engine = BinaryClassificationEngine(cv=2)
    scores = engine.fit(X, y)

    assert scores
    assert engine.predict(X.iloc[:3]).shape == (3,)
    assert engine.evaluate()["model"] == engine.best_name_
