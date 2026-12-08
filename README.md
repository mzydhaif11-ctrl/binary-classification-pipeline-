# Binary Classification Pipeline

A small scikit-learn package for training and evaluating binary classifiers on
numeric, tabular data. The package compares logistic regression, SVM, random
forest, gradient boosting, and soft voting with stratified cross-validation.
It then retains the candidate with the best macro-F1 score.

This project does not train or run a language model.

## Installation

Install from a local clone:

```bash
python -m pip install .
```

## Quick start

```python
from bcpipeline import BinaryClassifier

model = BinaryClassifier(cv=5, random_state=42)
cv_results = model.fit(X, y)
predictions = model.predict(X_new)
metrics = model.evaluate()

print(model.best_name_)
print(cv_results)
print(metrics)
```

`X` should be a pandas DataFrame or a two-dimensional array of numeric
features. `y` must contain exactly two classes, with enough examples in each
class for the requested cross-validation folds. Missing feature values are
imputed with the median. The evaluation metrics include accuracy, macro F1,
and a per-class classification report.

## Feature engineering

By default, the pipeline adds an interaction and ratio for the first two
features, plus squared terms for every feature. To choose the interaction pair,
pass two column names:

```python
model = BinaryClassifier(pair=("age", "income"))
```

## Other methods

- `predict_proba(X)` returns the fitted model's class probabilities.
- `feature_importance()` estimates permutation importance on the held-out test
  split.
- `save(path)` saves the fitted scikit-learn pipeline.
- `BinaryClassificationEngine` remains available as a compatibility alias for
  `BinaryClassifier`.

## Scope and evaluation

The classifier is intended for numeric tabular data. It does not process
documents or natural-language text. Model quality depends on the dataset and
should be measured on representative held-out data; no fixed accuracy is
promised by this package.

## Optional grid search

```python
clf = BinaryClassifier(cv=5, grid_search=True)
clf.fit(X, y)

print(clf.grid_results_)
print(clf.decision_threshold_)
```

## Trained model example

```bash
python examples/train_breast_cancer.py
```

This exports a fitted breast-cancer pipeline and its metrics under
[`models/`](/workspaces/binary-classification-pipeline-/models). See
[MODELS.md](/workspaces/binary-classification-pipeline-/MODELS.md).
