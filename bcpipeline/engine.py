"""Recovered binary classification engine.

This module preserves the original engine's feature engineering and model
comparison workflow while ensuring prediction and evaluation use the
cross-validated best model.
"""

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


class BinaryClassificationEngine:
    """Train and compare binary classifiers on numeric tabular data."""

    def __init__(self, random_state=42, cv=5):
        self.random_state = random_state
        self.cv = cv
        self.models_ = {}
        self.best_model_ = None
        self.best_name_ = None

    @staticmethod
    def add_features(X):
        """Add interaction, ratio, and squared numeric features."""
        X_new = pd.DataFrame(X).copy()
        cols = X_new.columns.tolist()
        if len(cols) >= 2:
            X_new["interaction"] = X_new[cols[0]] * X_new[cols[1]]
            X_new["ratio"] = X_new[cols[0]] / (X_new[cols[1]].abs() + 1e-8)
        for col in cols:
            X_new[f"{col}_sq"] = X_new[col] ** 2
        return X_new

    def fit(self, X, y, test_size=0.2):
        X = pd.DataFrame(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        X_train = self.add_features(X_train)
        self.X_test_, self.y_test_ = self.add_features(X_test), y_test

        estimators = {
            "LR": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state),
            "SVM": SVC(probability=True, class_weight="balanced", random_state=self.random_state),
            "RF": RandomForestClassifier(class_weight="balanced", random_state=self.random_state),
            "GBM": GradientBoostingClassifier(random_state=self.random_state),
        }
        self.models_ = {
            name: Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
            for name, estimator in estimators.items()
        }

        folds = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        scores = {}
        for name, model in self.models_.items():
            cv_scores = cross_val_score(model, X_train, y_train, cv=folds, scoring="f1")
            scores[name] = {"mean_f1": float(cv_scores.mean()), "std_f1": float(cv_scores.std())}

        self.best_name_ = max(scores, key=lambda name: scores[name]["mean_f1"])
        self.best_model_ = self.models_[self.best_name_].fit(X_train, y_train)
        return scores

    def predict(self, X):
        if self.best_model_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self.best_model_.predict(self.add_features(X))

    def evaluate(self):
        if self.best_model_ is None:
            raise RuntimeError("Call fit() before evaluate().")
        predictions = self.best_model_.predict(self.X_test_)
        return {
            "model": self.best_name_,
            "accuracy": accuracy_score(self.y_test_, predictions),
            "f1": f1_score(self.y_test_, predictions),
            "report": classification_report(self.y_test_, predictions, output_dict=True),
        }
