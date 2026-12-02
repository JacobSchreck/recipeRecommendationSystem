"""Sparse content, collaborative, and hybrid recipe recommenders."""

from __future__ import annotations

import ast
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def _list_text(value: object) -> str:
    """Convert a CSV string representation of a list into plain text."""

    if pd.isna(value):
        return ""
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return " ".join(str(item).replace("-", " ") for item in parsed)
        except (SyntaxError, ValueError):
            pass
        return value.replace("-", " ")
    return str(value)


class ContentRecommender:
    """TF-IDF content filtering over names, ingredients, tags, and descriptions."""

    def __init__(self, max_features: int = 15_000, min_df: int = 2):
        self.max_features = max_features
        self.min_df = min_df

    def fit(self, recipes: pd.DataFrame) -> "ContentRecommender":
        required = ["id", "name", "ingredients", "tags", "description"]
        self.recipes = recipes[required].drop_duplicates("id").reset_index(drop=True).copy()

        names = self.recipes["name"].fillna("").astype(str)
        ingredients = self.recipes["ingredients"].map(_list_text)
        tags = self.recipes["tags"].map(_list_text)
        descriptions = self.recipes["description"].fillna("").astype(str)
        # Ingredients are repeated once so they carry more weight than free-form prose.
        documents = names + " " + ingredients + " " + ingredients + " " + tags + " " + descriptions

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            # Unigrams match the lecture example and avoid constructing a
            # multi-million-entry bigram vocabulary before max_features applies.
            ngram_range=(1, 1),
            min_df=self.min_df,
            max_features=self.max_features,
            dtype=np.float32,
        )
        self.matrix = self.vectorizer.fit_transform(documents)
        self.id_to_row = pd.Series(self.recipes.index, index=self.recipes["id"]).to_dict()
        return self

    def search(self, text: str, limit: int = 10) -> pd.DataFrame:
        """Find existing recipes by a case-insensitive name fragment."""

        matches = self.recipes["name"].fillna("").str.contains(
            text, case=False, regex=False
        )
        return self.recipes.loc[matches, ["id", "name"]].head(limit).reset_index(drop=True)

    def similar_to(self, recipe_id: int, k: int = 10) -> pd.DataFrame:
        """Recommend recipes most similar to one recipe."""

        if recipe_id not in self.id_to_row:
            raise ValueError(f"Unknown recipe id: {recipe_id}")
        row = self.id_to_row[recipe_id]
        scores = (self.matrix @ self.matrix[row].T).toarray().ravel()
        scores[row] = -np.inf
        return self._top_results(scores, k)

    def profile_scores(self, ratings: Mapping[int, float]) -> np.ndarray:
        """Score all recipes against a profile built from explicit ratings."""

        known = [(self.id_to_row[rid], float(rating)) for rid, rating in ratings.items() if rid in self.id_to_row]
        if not known:
            raise ValueError("None of the rated recipe ids exist in the content model.")

        rows = [row for row, _ in known]
        weights = np.asarray([rating - 3.0 for _, rating in known], dtype=np.float32)
        if np.allclose(weights, 0):
            weights = np.ones_like(weights)
        profile = self.matrix[rows].multiply(weights[:, None]).sum(axis=0)
        profile = normalize(sparse.csr_matrix(profile))
        return (self.matrix @ profile.T).toarray().ravel()

    def recommend_for_profile(
        self, ratings: Mapping[int, float], k: int = 10
    ) -> pd.DataFrame:
        scores = self.profile_scores(ratings)
        for recipe_id in ratings:
            row = self.id_to_row.get(recipe_id)
            if row is not None:
                scores[row] = -np.inf
        return self._top_results(scores, k)

    def _top_results(self, scores: np.ndarray, k: int) -> pd.DataFrame:
        k = min(k, len(scores))
        top_rows = np.argpartition(scores, -k)[-k:]
        top_rows = top_rows[np.argsort(scores[top_rows])[::-1]]
        result = self.recipes.iloc[top_rows][["id", "name"]].copy()
        result.columns = ["recipe_id", "name"]
        result["score"] = scores[top_rows]
        return result.reset_index(drop=True)


class CollaborativeRecommender:
    """User-neighbor collaborative filtering using a sparse user-item matrix."""

    def __init__(
        self,
        min_user_ratings: int = 5,
        min_item_ratings: int = 5,
        n_neighbors: int = 40,
        shrinkage: float = 10.0,
    ):
        self.min_user_ratings = min_user_ratings
        self.min_item_ratings = min_item_ratings
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage

    def fit(
        self, interactions: pd.DataFrame, recipes: pd.DataFrame
    ) -> "CollaborativeRecommender":
        ratings = interactions.loc[
            interactions["rating"].between(1, 5),
            ["user_id", "recipe_id", "rating"],
        ]
        ratings = ratings.groupby(["user_id", "recipe_id"], as_index=False)["rating"].mean()

        # Repeat filtering so every retained row satisfies both thresholds.
        for _ in range(2):
            user_counts = ratings.groupby("user_id").size()
            ratings = ratings[
                ratings["user_id"].isin(user_counts[user_counts >= self.min_user_ratings].index)
            ]
            item_counts = ratings.groupby("recipe_id").size()
            ratings = ratings[
                ratings["recipe_id"].isin(item_counts[item_counts >= self.min_item_ratings].index)
            ]
        if ratings.empty:
            raise ValueError("No interactions remain after collaborative-filter thresholds.")

        self.user_ids = np.sort(ratings["user_id"].unique())
        self.recipe_ids = np.sort(ratings["recipe_id"].unique())
        self.user_to_row = {value: i for i, value in enumerate(self.user_ids)}
        self.recipe_to_col = {value: i for i, value in enumerate(self.recipe_ids)}

        rows = ratings["user_id"].map(self.user_to_row).to_numpy()
        cols = ratings["recipe_id"].map(self.recipe_to_col).to_numpy()
        values = ratings["rating"].to_numpy(dtype=np.float32)
        self.matrix = sparse.csr_matrix(
            (values, (rows, cols)),
            shape=(len(self.user_ids), len(self.recipe_ids)),
            dtype=np.float32,
        )
        self.neighbor_model = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
        self.neighbor_model.fit(self.matrix)

        item_count = np.asarray((self.matrix > 0).sum(axis=0)).ravel()
        item_sum = np.asarray(self.matrix.sum(axis=0)).ravel()
        self.global_mean = float(values.mean())
        self.item_fallback = (
            item_sum + self.shrinkage * self.global_mean
        ) / (item_count + self.shrinkage)

        names = recipes[["id", "name"]].drop_duplicates("id").set_index("id")["name"]
        self.recipe_names = names.reindex(self.recipe_ids).fillna("Unknown recipe").to_numpy()
        return self

    @property
    def eligible_recipe_ids(self) -> set[int]:
        return set(self.recipe_ids.tolist())

    def recommend_from_ratings(
        self, ratings: Mapping[int, float], k: int = 10
    ) -> pd.DataFrame:
        scores = self.score_from_ratings(ratings)
        return self._top_results(scores, k)

    def score_from_ratings(self, ratings: Mapping[int, float]) -> np.ndarray:
        """Return one predicted rating per collaborative-filter candidate."""

        query_cols, query_values = [], []
        for recipe_id, rating in ratings.items():
            col = self.recipe_to_col.get(recipe_id)
            if col is not None:
                query_cols.append(col)
                query_values.append(float(rating))

        scores = self.item_fallback.copy()
        if query_cols:
            query = sparse.csr_matrix(
                (query_values, ([0] * len(query_cols), query_cols)),
                shape=(1, len(self.recipe_ids)),
                dtype=np.float32,
            )
            neighbor_count = min(self.n_neighbors, self.matrix.shape[0])
            distances, indices = self.neighbor_model.kneighbors(
                query, n_neighbors=neighbor_count
            )
            similarities = np.clip(1.0 - distances.ravel(), 0.0, 1.0)
            useful = similarities > 0
            if useful.any():
                neighbor_rows = self.matrix[indices.ravel()[useful]]
                similarities = similarities[useful]
                numerator = np.asarray(neighbor_rows.T @ similarities).ravel()
                observed = neighbor_rows.copy()
                observed.data = np.ones_like(observed.data)
                denominator = np.asarray(observed.T @ similarities).ravel()
                has_votes = denominator > 0
                scores[has_votes] = numerator[has_votes] / denominator[has_votes]

        for recipe_id in ratings:
            col = self.recipe_to_col.get(recipe_id)
            if col is not None:
                scores[col] = -np.inf
        return scores

    def recommend_for_user(self, user_id: int, k: int = 10) -> pd.DataFrame:
        if user_id not in self.user_to_row:
            raise ValueError(f"Unknown or insufficient-history user id: {user_id}")
        row = self.matrix.getrow(self.user_to_row[user_id])
        ratings = {
            int(self.recipe_ids[col]): float(value)
            for col, value in zip(row.indices, row.data)
        }
        return self.recommend_from_ratings(ratings, k=k)

    def _top_results(self, scores: np.ndarray, k: int) -> pd.DataFrame:
        k = min(k, len(scores))
        top_cols = np.argpartition(scores, -k)[-k:]
        top_cols = top_cols[np.argsort(scores[top_cols])[::-1]]
        return pd.DataFrame(
            {
                "recipe_id": self.recipe_ids[top_cols],
                "name": self.recipe_names[top_cols],
                "score": scores[top_cols],
            }
        ).reset_index(drop=True)


class HybridRecommender:
    """Weighted hybrid of content similarity and collaborative predictions."""

    def __init__(
        self,
        content: ContentRecommender,
        collaborative: CollaborativeRecommender,
        collaborative_weight: float = 0.6,
        candidate_count: int = 300,
    ):
        if not 0 <= collaborative_weight <= 1:
            raise ValueError("collaborative_weight must be between 0 and 1")
        self.content = content
        self.collaborative = collaborative
        self.collaborative_weight = collaborative_weight
        self.candidate_count = candidate_count

    def recommend(
        self, ratings: Mapping[int, float], k: int = 10
    ) -> pd.DataFrame:
        content = self.content.recommend_for_profile(ratings, self.candidate_count)
        collaborative = self.collaborative.recommend_from_ratings(
            ratings, self.candidate_count
        )
        return self.combine(content, collaborative, k)

    def combine(
        self,
        content: pd.DataFrame,
        collaborative: pd.DataFrame,
        k: int,
    ) -> pd.DataFrame:
        left = content.rename(columns={"score": "content_similarity"})
        right = collaborative.rename(columns={"score": "collaborative_rating"})
        combined = left.merge(
            right,
            on="recipe_id",
            how="outer",
            suffixes=("_content", "_collaborative"),
        )
        combined["name"] = combined["name_content"].combine_first(
            combined["name_collaborative"]
        )
        # Cosine similarity [-1, 1] is mapped onto the rating scale [1, 5].
        content_rating = (3.0 + 2.0 * combined["content_similarity"]).clip(1, 5)
        content_rating = content_rating.fillna(3.0)
        collaborative_rating = combined["collaborative_rating"].fillna(
            self.collaborative.global_mean
        )
        weight = self.collaborative_weight
        combined["score"] = weight * collaborative_rating + (1 - weight) * content_rating
        return (
            combined.sort_values("score", ascending=False)
            .loc[:, ["recipe_id", "name", "score"]]
            .head(k)
            .reset_index(drop=True)
        )
