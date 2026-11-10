"""Tabular binary classification with preprocessing and model selection."""

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Add interaction, ratio, and squared features to numeric tabular data."""

    def __init__(self, pair=None, add_squares=True):
        self.pair = pair
        self.add_squares = add_squares

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        if self.pair is None and len(self.columns_) >= 2:
            self.pair_ = tuple(self.columns_[:2])
        else:
            self.pair_ = self.pair

        if self.pair_ is not None:
            if len(self.pair_) != 2:
                raise ValueError("pair must contain exactly two column names.")
            missing = [column for column in self.pair_ if column not in self.columns_]
            if missing:
                raise ValueError(f"Feature pair contains unknown columns: {missing}")
        return self

    def transform(self, X):
        missing = [column for column in self.columns_ if column not in X.columns]
        if missing:
            raise ValueError(f"Input is missing training columns: {missing}")

        X = X[self.columns_].copy()
        if self.pair_ is not None:
            first, second = self.pair_
            X["interaction"] = X[first] * X[second]
            X["ratio"] = X[first] / (X[second].abs() + 1e-8)
        if self.add_squares:
            for column in self.columns_:
                X[f"{column}_sq"] = X[column] ** 2
        return X


class BinaryClassifier:
    """Compare binary classifiers and retain the best cross-validated model."""

    def __init__(self, random_state=42, pair=None, cv=5, n_jobs=-1):
        if cv < 2:
            raise ValueError("cv must be at least 2.")

        self.random_state = random_state
        self.pair = pair
        self.cv = cv
        self.n_jobs = n_jobs
        self.cv_results_ = {}
        self.best_name_ = None
        self.model_ = None

    def _preprocessor(self):
        return [
            ("features", FeatureAdder(pair=self.pair)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]

    def _estimators(self):
        random_state = self.random_state
        return {
            "LR": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=random_state
            ),
            "SVM": SVC(
                probability=True, class_weight="balanced", random_state=random_state
            ),
            "RF": RandomForestClassifier(
                class_weight="balanced", n_jobs=1, random_state=random_state
            ),
            "GBM": GradientBoostingClassifier(random_state=random_state),
        }

    @staticmethod
    def _validate_data(X, y):
        X = pd.DataFrame(X)
        y = pd.Series(y)

        if X.empty or X.shape[1] == 0:
            raise ValueError("X must contain at least one row and one feature.")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")
        if X.columns.has_duplicates:
            raise ValueError("Feature column names must be unique.")
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError("All features must be numeric.")
        if y.isna().any():
            raise ValueError("Target labels cannot contain missing values.")
        if y.nunique() != 2:
            raise ValueError("BinaryClassifier requires exactly two target classes.")
        return X, y

    def fit(self, X, y, test_size=0.2):
        X, y = self._validate_data(X, y)
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )
        class_counts = y_train.value_counts()
        if class_counts.min() < self.cv:
            raise ValueError(
                "Each class needs at least cv examples in the training split. "
                "Reduce cv or provide more data."
            )

        self.X_test_, self.y_test_ = X_test, y_test
        estimators = self._estimators()
        candidates = {
            name: Pipeline(self._preprocessor() + [("clf", estimator)])
            for name, estimator in estimators.items()
        }
        candidates["ENSEMBLE"] = Pipeline(
            self._preprocessor()
            + [("clf", VotingClassifier(list(estimators.items()), voting="soft"))]
        )

        folds = StratifiedKFold(
            n_splits=self.cv, shuffle=True, random_state=self.random_state
        )
        self.cv_results_ = {}
        for name, model in candidates.items():
            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=folds,
                scoring="f1_macro",
                n_jobs=self.n_jobs,
            )
            self.cv_results_[name] = (scores.mean(), scores.std())

        self.best_name_ = max(
            self.cv_results_, key=lambda name: self.cv_results_[name][0]
        )
        self.model_ = clone(candidates[self.best_name_]).fit(X_train, y_train)
        return self.cv_results_

    def _require_fitted(self):
        if self.model_ is None:
            raise RuntimeError("Call fit() before using the model.")

    def predict(self, X):
        self._require_fitted()
        return self.model_.predict(pd.DataFrame(X))

    def predict_proba(self, X):
        self._require_fitted()
        return self.model_.predict_proba(pd.DataFrame(X))

    def evaluate(self):
        self._require_fitted()
        predictions = self.model_.predict(self.X_test_)
        return {
            "model": self.best_name_,
            "accuracy": accuracy_score(self.y_test_, predictions),
            "f1_macro": f1_score(self.y_test_, predictions, average="macro"),
            "report": classification_report(
                self.y_test_, predictions, output_dict=True, zero_division=0
            ),
        }

    def feature_importance(self, n_repeats=10):
        self._require_fitted()
        result = permutation_importance(
            self.model_,
            self.X_test_,
            self.y_test_,
            scoring="f1_macro",
            n_repeats=n_repeats,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        return pd.Series(
            result.importances_mean, index=self.X_test_.columns
        ).sort_values(ascending=False)

    def save(self, path):
        """Save the fitted scikit-learn pipeline for later inference."""
        self._require_fitted()
        joblib.dump(self.model_, path)

    @staticmethod
    def load(path):
        """Load a saved scikit-learn pipeline (not a BinaryClassifier instance)."""
        return joblib.load(path)
