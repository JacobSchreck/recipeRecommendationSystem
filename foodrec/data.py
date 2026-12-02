"""Loading and small, shared data-preparation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


NUTRITION_COLUMNS = [
    "calories",
    "total_fat",
    "sugar",
    "sodium",
    "protein",
    "saturated_fat",
    "carbohydrates",
]

RECIPE_COLUMNS = [
    "name",
    "id",
    "minutes",
    "tags",
    "nutrition",
    "n_steps",
    "description",
    "ingredients",
    "n_ingredients",
]

INTERACTION_COLUMNS = ["user_id", "recipe_id", "date", "rating"]


def load_data(data_dir: str | Path = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only the columns used by the project to keep memory use modest."""

    data_dir = Path(data_dir)
    recipes = pd.read_csv(data_dir / "RAW_recipes.csv", usecols=RECIPE_COLUMNS)
    interactions = pd.read_csv(
        data_dir / "RAW_interactions.csv", usecols=INTERACTION_COLUMNS
    )
    return recipes, interactions


def numeric_recipe_features(recipes: pd.DataFrame) -> pd.DataFrame:
    """Turn recipe nutrition strings into seven numeric columns."""

    nutrition = (
        recipes["nutrition"]
        .astype("string")
        .str.strip("[]")
        .str.split(",", expand=True)
        .reindex(columns=range(7))
        .apply(pd.to_numeric, errors="coerce")
    )
    nutrition.columns = NUTRITION_COLUMNS

    numeric = recipes[["id", "minutes", "n_steps", "n_ingredients"]].copy()
    numeric["log_minutes"] = np.log1p(numeric["minutes"].clip(lower=0))
    numeric = pd.concat(
        [numeric.reset_index(drop=True), nutrition.reset_index(drop=True)], axis=1
    )
    return numeric.drop(columns="minutes").drop_duplicates("id")


def prepare_regression_data(
    recipes: pd.DataFrame,
    interactions: pd.DataFrame,
    sample_size: int | None = 30_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a reproducible rating-regression sample.

    Food.com uses rating 0 for interactions without a positive 1--5 rating, so
    those rows are not valid targets for this experiment.
    """

    ratings = interactions.loc[
        interactions["rating"].between(1, 5), ["recipe_id", "rating"]
    ]
    if sample_size is not None and len(ratings) > sample_size:
        ratings = ratings.sample(sample_size, random_state=random_state)

    model_data = ratings.merge(
        numeric_recipe_features(recipes),
        left_on="recipe_id",
        right_on="id",
        how="inner",
        validate="many_to_one",
    )
    feature_columns = ["log_minutes", "n_steps", "n_ingredients", *NUTRITION_COLUMNS]
    X = model_data[feature_columns].replace([np.inf, -np.inf], np.nan)
    y = model_data["rating"].astype(float)
    return X, y
