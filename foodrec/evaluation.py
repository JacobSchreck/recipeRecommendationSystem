"""Leakage-aware offline ranking evaluation with recommendation metrics at K."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from .recommenders import CollaborativeRecommender, ContentRecommender


def ranking_metrics_at_k(
    recommended: Iterable[int], relevant: Iterable[int], k: int
) -> dict[str, float]:
    """Calculate Precision, Recall, Average Precision, and NDCG at K."""

    ranked = list(recommended)[:k]
    relevant_set = set(relevant)
    hits = np.asarray([item in relevant_set for item in ranked], dtype=float)

    precision = float(hits.sum() / k)
    recall = float(hits.sum() / len(relevant_set)) if relevant_set else 0.0
    if relevant_set:
        precision_by_rank = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        average_precision = float(
            (precision_by_rank * hits).sum() / min(len(relevant_set), k)
        )
    else:
        average_precision = 0.0

    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float((hits * discounts).sum())
    ideal_hits = min(len(relevant_set), k)
    ideal_dcg = float(discounts[:ideal_hits].sum()) if ideal_hits else 0.0
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
    return {
        "Precision": precision,
        "Recall": recall,
        "MAP": average_precision,
        "NDCG": ndcg,
    }


def leave_one_out_split(
    interactions: pd.DataFrame,
    evaluation_users: int = 50,
    min_history: int = 5,
    relevant_rating: float = 4.0,
    min_item_ratings: int = 6,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each sampled user's latest relevant rating.

    Users retain at least ``min_history`` earlier ratings. Items need one more
    interaction than the collaborative filter threshold so the held-out item
    can remain a candidate after removal.
    """

    data = interactions.loc[
        interactions["rating"].between(1, 5),
        ["user_id", "recipe_id", "date", "rating"],
    ].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.sort_values(["user_id", "date"])

    user_counts = data.groupby("user_id").size()
    item_counts = data.groupby("recipe_id").size()
    # Select the actual last interaction first. Filtering items before this step
    # could expose a later interaction to the model and leak future information.
    latest = data.groupby("user_id", sort=False).tail(1)
    latest = latest[
        latest["user_id"].isin(user_counts[user_counts >= min_history + 1].index)
        & latest["recipe_id"].isin(item_counts[item_counts >= min_item_ratings].index)
        & (latest["rating"] >= relevant_rating)
    ]
    if latest.empty:
        raise ValueError("No users satisfy the leave-one-out evaluation criteria.")

    holdout = latest.sample(
        n=min(evaluation_users, len(latest)), random_state=random_state
    )
    train = data.drop(index=holdout.index)
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def _mean_user_metrics(
    recommendations: Mapping[int, list[int]],
    ground_truth: Mapping[int, set[int]],
    k: int,
) -> dict[str, float]:
    rows = [
        ranking_metrics_at_k(recommendations[user], ground_truth[user], k)
        for user in ground_truth
        if user in recommendations
    ]
    return pd.DataFrame(rows).mean().to_dict() if rows else {
        "Precision": 0.0,
        "Recall": 0.0,
        "MAP": 0.0,
        "NDCG": 0.0,
    }


def run_offline_ranking_evaluation(
    recipes: pd.DataFrame,
    interactions: pd.DataFrame,
    k_values: tuple[int, ...] = (5, 10, 20),
    evaluation_users: int = 50,
    negative_candidates: int = 99,
    max_features: int = 15_000,
    random_state: int = 42,
    return_models: bool = False,
) -> pd.DataFrame | tuple[
    pd.DataFrame, ContentRecommender, CollaborativeRecommender
]:
    """Evaluate ranking with one held-out dish and sampled unseen candidates."""

    train, holdout = leave_one_out_split(
        interactions,
        evaluation_users=evaluation_users,
        random_state=random_state,
    )
    content_model = ContentRecommender(max_features=max_features).fit(recipes)
    collaborative_model = CollaborativeRecommender().fit(train, recipes)
    max_k = max(k_values)
    histories = {
        user: group.groupby("recipe_id")["rating"].mean().to_dict()
        for user, group in train[train["user_id"].isin(holdout["user_id"])].groupby("user_id")
    }
    all_ground_truth = {
        int(row.user_id): {int(row.recipe_id)} for row in holdout.itertuples()
    }
    collaborative_catalog = collaborative_model.eligible_recipe_ids
    ground_truth = {
        user: items
        for user, items in all_ground_truth.items()
        if next(iter(items)) in collaborative_catalog
    }
    if not ground_truth:
        raise ValueError("No held-out dishes remain in the collaborative candidate catalog.")

    rng = np.random.default_rng(random_state)
    catalog = collaborative_model.recipe_ids
    recommendations: dict[str, dict[int, list[int]]] = {
        "Content TF-IDF": {},
        "User collaborative": {},
        "Weighted hybrid": {},
    }

    for user_id, relevant_items in ground_truth.items():
        profile = histories[user_id]
        relevant_id = next(iter(relevant_items))
        blocked = set(profile) | relevant_items
        negative_pool = np.asarray([item for item in catalog if item not in blocked])
        negative_count = min(negative_candidates, len(negative_pool))
        negatives = rng.choice(negative_pool, size=negative_count, replace=False)
        candidate_ids = np.append(negatives, relevant_id).astype(int)

        content_all = content_model.profile_scores(profile)
        collaborative_all = collaborative_model.score_from_ratings(profile)
        content_scores = np.asarray(
            [content_all[content_model.id_to_row[item]] for item in candidate_ids]
        )
        collaborative_scores = np.asarray(
            [collaborative_all[collaborative_model.recipe_to_col[item]] for item in candidate_ids]
        )
        hybrid_scores = 0.6 * collaborative_scores + 0.4 * np.clip(
            3.0 + 2.0 * content_scores, 1.0, 5.0
        )

        for model_name, scores in [
            ("Content TF-IDF", content_scores),
            ("User collaborative", collaborative_scores),
            ("Weighted hybrid", hybrid_scores),
        ]:
            order = np.argsort(scores)[::-1][:max_k]
            recommendations[model_name][user_id] = candidate_ids[order].tolist()

    rows = []
    for model_name, model_recommendations in recommendations.items():
        for k in k_values:
            metrics = _mean_user_metrics(model_recommendations, ground_truth, k)
            rows.append(
                {
                    "Model": model_name,
                    "K": k,
                    **{f"{name}@K": value for name, value in metrics.items()},
                    "Evaluated users": len(ground_truth),
                    "Candidate items": negative_candidates + 1,
                }
            )
    results = pd.DataFrame(rows).sort_values(
        ["K", "NDCG@K"], ascending=[True, False]
    )
    if return_models:
        return results, content_model, collaborative_model
    return results
