"""Comparable rating-regression experiments for the course model families."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .data import prepare_regression_data


def _scaled(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def _tree_model(model):
    return make_pipeline(SimpleImputer(strategy="median"), model)


def regression_models(random_state: int = 42) -> dict[str, object]:
    """Regression counterparts of the model families used in the course."""

    tree = DecisionTreeRegressor(
        max_depth=12, min_samples_leaf=20, random_state=random_state
    )
    return {
        "Global mean (baseline)": _tree_model(DummyRegressor(strategy="mean")),
        "Linear regression": _scaled(LinearRegression()),
        "K-nearest neighbors": _scaled(
            KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1)
        ),
        "Decision tree": _tree_model(tree),
        "Random forest": _tree_model(
            RandomForestRegressor(
                n_estimators=60,
                max_depth=16,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "Bagging": _tree_model(
            BaggingRegressor(
                estimator=DecisionTreeRegressor(
                    max_depth=12, min_samples_leaf=10, random_state=random_state
                ),
                n_estimators=30,
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "AdaBoost": _tree_model(
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(
                    max_depth=4, min_samples_leaf=20, random_state=random_state
                ),
                n_estimators=50,
                learning_rate=0.05,
                random_state=random_state,
            )
        ),
        "Support vector regression": _scaled(
            SVR(kernel="rbf", C=2.0, epsilon=0.2, cache_size=1000)
        ),
        "Stacking": _scaled(
            StackingRegressor(
                estimators=[
                    ("linear", Ridge(alpha=1.0)),
                    (
                        "tree",
                        DecisionTreeRegressor(
                            max_depth=8,
                            min_samples_leaf=20,
                            random_state=random_state,
                        ),
                    ),
                    ("knn", KNeighborsRegressor(n_neighbors=25, weights="distance")),
                ],
                final_estimator=Ridge(alpha=1.0),
                cv=3,
                n_jobs=-1,
            )
        ),
        "Neural network (MLP)": _scaled(
            MLPRegressor(
                hidden_layer_sizes=(48, 24),
                early_stopping=True,
                max_iter=120,
                random_state=random_state,
            )
        ),
    }


def compare_regression_models(
    recipes: pd.DataFrame,
    interactions: pd.DataFrame,
    sample_size: int = 30_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit every model on the same split and return a fair comparison table."""

    X, y = prepare_regression_data(
        recipes, interactions, sample_size=sample_size, random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    rows = []
    for name, model in regression_models(random_state).items():
        start = perf_counter()
        model.fit(X_train, y_train)
        # A recommender cannot emit ratings outside the dataset's 1--5 scale.
        predictions = np.clip(model.predict(X_test), 1.0, 5.0)
        rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
                "R2": r2_score(y_test, predictions),
                "Fit seconds": perf_counter() - start,
                "Train rows": len(X_train),
                "Test rows": len(X_test),
            }
        )

    return pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
